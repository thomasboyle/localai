// End-to-end check of the production NVFP4 CPU path through the public ggml API.
// No GGUF / model: random weights are quantized in memory. Compares ggml_mul_mat / ggml_mul_mat_id
// against a double-precision reference on dequantized NVFP4 weights x dequantized Q8_0 activations.
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

static std::mt19937 rng(42);
static void fill(std::vector<float> & v, float sc) {
    std::normal_distribution<float> d(0.f, sc);
    for (auto & x : v) x = d(rng);
}

static std::vector<float> roundtrip(ggml_type t, const std::vector<float> & src, int64_t k, int64_t rows) {
    const size_t rs = ggml_row_size(t, k);
    std::vector<uint8_t> q(rs * rows);
    if (t == GGML_TYPE_Q8_0) {
        // quantize activations exactly as the CPU backend does (SIMD from_float), not the reference quantizer
        const auto * cpu = ggml_get_type_traits_cpu(t);
        for (int64_t r = 0; r < rows; ++r) cpu->from_float(src.data() + r * k, q.data() + r * rs, k);
    } else {
        ggml_quantize_chunk(t, src.data(), q.data(), 0, rows, k, nullptr);
    }
    std::vector<float> out(src.size());
    const auto * tr = ggml_get_type_traits(t);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(q.data() + r * rs, out.data() + r * k, k);
    return out;
}

struct Res { double err_rms; double ms; double med; };

// dense: W [K x N] nvfp4, X [K x M] f32
static Res run_dense(int64_t K, int64_t N, int64_t M, int nth, int reps, bool check) {
    size_t mem = ggml_row_size(GGML_TYPE_NVFP4, K) * N + (size_t) K * M * 4 * 3 + (size_t) N * M * 4 + 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::vector<float> w(K * N), x(K * M);
    fill(w, 0.02f); fill(x, 1.0f);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, N);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, w.data(), W->data, 0, N, K, nullptr);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    memcpy(X->data, x.data(), x.size() * 4);
    ggml_tensor * S = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ((float *) S->data)[0] = 1.0f;
    ggml_tensor * Y = ggml_mul_mat_ext(ctx, W, X, S, nullptr);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    Res res = { 0, 0, 0 };
    if (check) {
        const auto wd = roundtrip(GGML_TYPE_NVFP4, w, K, N);
        const auto xd = roundtrip(GGML_TYPE_Q8_0, x, K, M);
        double se = 0, sr = 0, me = 0;
        const float * y = (const float *) Y->data;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
                double ref = 0;
                for (int64_t k = 0; k < K; ++k) ref += (double) wd[n * K + k] * xd[m * K + k];
                const double e = fabs(y[m * N + n] - ref);
                se += e * e; sr += ref * ref; me = std::max(me, e);
            }
        res.err_rms = me / sqrt(sr / (double) (N * M));
    }
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }
    if (!t.empty()) { std::sort(t.begin(), t.end()); res.ms = t[0]; res.med = t[t.size() / 2]; }
    ggml_free(ctx);
    return res;
}

// MoE: as [K x N x E] nvfp4, b [K x U x T] f32, ids [U x T]
static Res run_moe(int64_t K, int64_t N, int64_t E, int64_t U, int64_t T, int nth, int reps, bool check) {
    size_t mem = ggml_row_size(GGML_TYPE_NVFP4, K) * N * E + (size_t) K * U * T * 4 * 3 + (size_t) N * U * T * 4 + 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::vector<float> w(K * N * E), x(K * U * T);
    fill(w, 0.02f); fill(x, 1.0f);
    ggml_tensor * A = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, N, E);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, w.data(), A->data, 0, N * E, K, nullptr);
    ggml_tensor * B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, U, T);
    memcpy(B->data, x.data(), x.size() * 4);
    ggml_tensor * I = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
    std::vector<int32_t> ids(U * T);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> p(E);
        for (int e = 0; e < E; ++e) p[e] = e;
        std::shuffle(p.begin(), p.end(), rng);
        for (int64_t u = 0; u < U; ++u) ids[t * U + u] = p[u];
    }
    memcpy(I->data, ids.data(), ids.size() * 4);
    ggml_tensor * S = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ((float *) S->data)[0] = 1.0f;
    ggml_tensor * Y = ggml_mul_mat_id_ext(ctx, A, B, I, S, nullptr); // [N x U x T]
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    Res res = { 0, 0, 0 };
    if (check) {
        const auto wd = roundtrip(GGML_TYPE_NVFP4, w, K, N * E);
        const auto xd = roundtrip(GGML_TYPE_Q8_0, x, K, U * T);
        double sr = 0, me = 0;
        const float * y = (const float *) Y->data;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t u = 0; u < U; ++u) {
                const int e = ids[t * U + u];
                for (int64_t n = 0; n < N; ++n) {
                    double ref = 0;
                    for (int64_t k = 0; k < K; ++k) ref += (double) wd[(e * N + n) * K + k] * xd[(t * U + u) * K + k];
                    const double err = fabs(y[(t * U + u) * N + n] - ref);
                    sr += ref * ref; me = std::max(me, err);
                }
            }
        res.err_rms = me / sqrt(sr / (double) (N * U * T));
    }
    std::vector<double> tt;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        tt.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }
    if (!tt.empty()) { std::sort(tt.begin(), tt.end()); res.ms = tt[0]; res.med = tt[tt.size() / 2]; }
    ggml_free(ctx);
    return res;
}

int main(int argc, char ** argv) {
    const bool perf = argc > 1 && !strcmp(argv[1], "perf");
    const int nth = argc > 2 ? atoi(argv[2]) : 8;
    int fails = 0;
    auto chk = [&](const char * name, Res r) {
        const bool ok = r.err_rms < 1e-4;
        if (!ok) fails++;
        printf("  %-34s max err/rms %.2e  %s\n", name, r.err_rms, ok ? "ok" : "FAIL");
    };
    if (!perf) {
        printf("correctness (production ggml CPU path, nth=%d):\n", nth);
        const int64_t Ms[] = { 1, 2, 3, 7, 8, 9, 16, 33 };
        for (int64_t M : Ms) {
            char nm[64]; snprintf(nm, sizeof nm, "dense K=1024 N=203 M=%lld", (long long) M);
            chk(nm, run_dense(1024, 203, M, nth, 0, true));
        }
        chk("dense K=2304 N=512 M=40", run_dense(2304, 512, 40, nth, 0, true));
        chk("dense K=1152 N=17 M=1 (tiny, tail rows)", run_dense(1152, 17, 1, nth, 0, true));
        chk("moe K=1024 N=130 E=8 U=2 T=1", run_moe(1024, 130, 8, 2, 1, nth, 0, true));
        chk("moe K=1024 N=130 E=8 U=2 T=37", run_moe(1024, 130, 8, 2, 37, nth, 0, true));
        chk("moe K=2048 N=256 E=16 U=4 T=64", run_moe(2048, 256, 16, 4, 64, nth, 0, true));
        printf("correctness: %s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    }
    if (argc > 3 && !strcmp(argv[3], "decode")) {
        // decode-shaped: one column; weights 4096x4096 (9.4 MB, L3-resident) and 4096x14336 (33 MB, DRAM)
        Res a = run_dense(4096, 4096, 1, nth, 3000, false);
        Res b = run_dense(4096, 14336, 1, nth, 1000, false);
        Res c = run_moe(2048, 1024, 32, 4, 1, nth, 3000, false);
        printf("  dense 4096x4096   M=1  best %.4f ms  median %.4f ms\n", a.ms, a.med);
        printf("  dense 4096x14336  M=1  best %.4f ms  median %.4f ms  (%.1f GB/s weights @median)\n", b.ms, b.med, ggml_row_size(GGML_TYPE_NVFP4, 4096) * 14336.0 / (b.med * 1e6));
        printf("  moe 32x(2048x1024) U=4 T=1 best %.4f ms  median %.4f ms\n", c.ms, c.med);
        return 0;
    }
    printf("perf (best of N graph computes, nth=%d):\n", nth);
    struct D { int64_t K, N, M; int reps; } ds[] = { { 4096, 4096, 1, 200 }, { 4096, 4096, 8, 60 }, { 4096, 4096, 128, 10 }, { 4096, 4096, 512, 5 } };
    for (auto d : ds) {
        Res r = run_dense(d.K, d.N, d.M, nth, d.reps, false);
        const double gf = 2.0 * d.K * d.N * d.M / (r.ms * 1e6);
        printf("  dense K=%lld N=%lld M=%-4lld best %8.3f ms  median %8.3f ms  %7.1f GFLOP/s\n", (long long) d.K, (long long) d.N, (long long) d.M, r.ms, r.med, gf);
    }
    struct Mo { int64_t K, N, E, U, T; int reps; } ms[] = { { 2048, 1024, 32, 4, 1, 200 }, { 2048, 1024, 32, 4, 128, 10 }, { 2048, 1024, 32, 4, 512, 4 } };
    for (auto m : ms) {
        Res r = run_moe(m.K, m.N, m.E, m.U, m.T, nth, m.reps, false);
        const double gf = 2.0 * m.K * m.N * m.U * m.T / (r.ms * 1e6);
        printf("  moe K=%lld N=%lld E=%lld U=%lld T=%-4lld best %8.3f ms  median %8.3f ms  %7.1f GFLOP/s\n", (long long) m.K, (long long) m.N, (long long) m.E, (long long) m.U, (long long) m.T, r.ms, r.med, gf);
    }
    return 0;
}
