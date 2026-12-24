// Sync-Lattice ME-KV Hardware Verification Benchmark
//
// Verifies on real NVIDIA silicon (Pascal GP104 sm_61 through Blackwell):
//   1. Real NVENC Motion-Estimation-Only (nvEncRunMotionEstimationOnly) alignment lock rate,
//      duplicate recall, and latency on 16x16 Sync-Lattice KV macroblocks (when built with
//      -DNVENC_MEKV_ENABLE_NVENC=1 and NVIDIA Video Codec SDK's nvEncodeAPI.h).
//   2. Zero-SM contention overlap: runs decode FlashAttention on CUDA SMs alone vs concurrently
//      with NVENC ME-only on a background host thread.
//   3. End-to-end log(c)-biased decode attention bandwidth speedup (uncompacted vs compacted KV)
//      plus exact numerical cosine-similarity verification.

#include "nvenc_mekv.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <random>
#include <thread>
#include <atomic>
#include <chrono>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef NVENC_MEKV_ENABLE_NVENC
#include <nvEncodeAPI.h>
#endif

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err_ = (call);                                                                \
        if (err_ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

#define CU_CHECK(call)                                                                            \
    do {                                                                                          \
        CUresult res_ = (call);                                                                   \
        if (res_ != CUDA_SUCCESS) {                                                               \
            fprintf(stderr, "CUDA driver error %s:%d: code=%d\n", __FILE__, __LINE__, (int)res_); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

namespace {

struct BenchConfig {
    int n_heads = 256;          // 32 layers * 8 GQA KV heads (Llama-3 8B / Nanbeige4.3-3B)
    int kv_len = 16384;         // Uncompacted KV context length for attention benchmark
    float compaction = 2.63f;   // Measured semantic-head compaction ratio from nvenc_mekv_sim.py
    int attn_iters = 40;
    int me_iters = 20;
};

#ifdef NVENC_MEKV_ENABLE_NVENC
class NvencMeOnlySession {
public:
    NvencMeOnlySession(CUcontext cu_ctx, uint32_t width, uint32_t height)
        : width_(width), height_(height) {
#ifdef _WIN32
        lib_ = LoadLibraryA("nvEncodeAPI64.dll");
        if (!lib_) {
            fprintf(stderr, "[NVENC] Failed to load nvEncodeAPI64.dll\n");
            exit(1);
        }
        auto create_fn = reinterpret_cast<PNVENCODEAPICREATEINSTANCE>(
            GetProcAddress(reinterpret_cast<HMODULE>(lib_), "NvEncodeAPICreateInstance"));
#else
        lib_ = dlopen("libnvidia-encode.so.1", RTLD_LAZY);
        if (!lib_) {
            fprintf(stderr, "[NVENC] Failed to load libnvidia-encode.so.1: %s\n", dlerror());
            exit(1);
        }
        auto create_fn = reinterpret_cast<PNVENCODEAPICREATEINSTANCE>(
            dlsym(lib_, "NvEncodeAPICreateInstance"));
#endif
        if (!create_fn) {
            fprintf(stderr, "[NVENC] Could not resolve NvEncodeAPICreateInstance\n");
            exit(1);
        }

        memset(&fns_, 0, sizeof(fns_));
        fns_.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        NVENCSTATUS st = create_fn(&fns_);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] NvEncodeAPICreateInstance failed: %d\n", (int)st);
            exit(1);
        }

        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open_p{};
        open_p.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open_p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        open_p.device = cu_ctx;
        open_p.apiVersion = NVENCAPI_VERSION;
        st = fns_.nvEncOpenEncodeSessionEx(&open_p, &encoder_);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] nvEncOpenEncodeSessionEx failed: %d\n", (int)st);
            exit(1);
        }

        NV_ENC_INITIALIZE_PARAMS init_p{};
        init_p.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init_p.encodeGUID = NV_ENC_CODEC_H264_GUID;
        init_p.presetGUID = NV_ENC_PRESET_P4_GUID;
        init_p.encodeWidth = width_;
        init_p.encodeHeight = height_;
        init_p.darWidth = width_;
        init_p.darHeight = height_;
        init_p.maxEncodeWidth = width_;
        init_p.maxEncodeHeight = height_;
        init_p.frameRateNum = 30;
        init_p.frameRateDen = 1;
        init_p.enablePTD = 0;
        init_p.enableMEOnlyMode = 1;
        st = fns_.nvEncInitializeEncoder(encoder_, &init_p);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] nvEncInitializeEncoder(MEOnly) failed: %d\n", (int)st);
            exit(1);
        }

        NV_ENC_CREATE_MV_BUFFER mv_p{};
        mv_p.version = NV_ENC_CREATE_MV_BUFFER_VER;
        st = fns_.nvEncCreateMVBuffer(encoder_, &mv_p);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] nvEncCreateMVBuffer failed: %d\n", (int)st);
            exit(1);
        }
        mv_buf_ = mv_p.mvBuffer;
    }

    ~NvencMeOnlySession() {
        if (encoder_) {
            if (reg_in_) fns_.nvEncUnregisterResource(encoder_, reg_in_);
            if (reg_ref_) fns_.nvEncUnregisterResource(encoder_, reg_ref_);
            if (mv_buf_) fns_.nvEncDestroyMVBuffer(encoder_, mv_buf_);
            fns_.nvEncDestroyEncoder(encoder_);
        }
#ifdef _WIN32
        if (lib_) FreeLibrary(reinterpret_cast<HMODULE>(lib_));
#else
        if (lib_) dlclose(lib_);
#endif
    }

    void register_nv12_surfaces(void * d_in_nv12, void * d_ref_nv12, uint32_t pitch) {
        pitch_ = pitch;
        auto reg_one = [&](void * ptr) {
            NV_ENC_REGISTER_RESOURCE r{};
            r.version = NV_ENC_REGISTER_RESOURCE_VER;
            r.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            r.width = width_;
            r.height = height_;
            r.pitch = pitch_;
            r.resourceToRegister = ptr;
            r.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
            r.bufferUsage = NV_ENC_INPUT_IMAGE;
            NVENCSTATUS st = fns_.nvEncRegisterResource(encoder_, &r);
            if (st != NV_ENC_SUCCESS) {
                fprintf(stderr, "[NVENC] nvEncRegisterResource failed: %d\n", (int)st);
                exit(1);
            }
            return r.registeredResource;
        };
        reg_in_ = reg_one(d_in_nv12);
        reg_ref_ = reg_one(d_ref_nv12);
    }

    // Runs hardware ME-only and copies unpacked MeMvEntry records into `out_host`.
    void run(std::vector<nvenc_mekv::MeMvEntry> & out_host) {
        NV_ENC_MAP_INPUT_RESOURCE map_in{};
        map_in.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map_in.registeredResource = reg_in_;
        NV_ENC_MAP_INPUT_RESOURCE map_ref{};
        map_ref.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map_ref.registeredResource = reg_ref_;

        NVENCSTATUS st = fns_.nvEncMapInputResource(encoder_, &map_in);
        if (st != NV_ENC_SUCCESS) { fprintf(stderr, "[NVENC] map_in failed: %d\n", (int)st); exit(1); }
        st = fns_.nvEncMapInputResource(encoder_, &map_ref);
        if (st != NV_ENC_SUCCESS) { fprintf(stderr, "[NVENC] map_ref failed: %d\n", (int)st); exit(1); }

        NV_ENC_MEONLY_PARAMS me{};
        me.version = NV_ENC_MEONLY_PARAMS_VER;
        me.inputWidth = width_;
        me.inputHeight = height_;
        me.inputBuffer = map_in.mappedResource;
        me.referenceFrame = map_ref.mappedResource;
        me.mvBuffer = mv_buf_;
        me.viewID = 0;

        st = fns_.nvEncRunMotionEstimationOnly(encoder_, &me);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] nvEncRunMotionEstimationOnly failed: %d\n", (int)st);
            exit(1);
        }

        NV_ENC_LOCK_BITSTREAM lock{};
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = mv_buf_;
        st = fns_.nvEncLockBitstream(encoder_, &lock);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "[NVENC] nvEncLockBitstream(mv) failed: %d\n", (int)st);
            exit(1);
        }

        const size_t n_mbs = (size_t)(width_ / 16) * (height_ / 16);
        out_host.resize(n_mbs);
        const auto * mv_data = reinterpret_cast<const NV_ENC_H264_MV_DATA *>(lock.bitstreamBufferPtr);
        for (size_t i = 0; i < n_mbs; ++i) {
            out_host[i].mvx_qpel = mv_data[i].mv[0].mvx;
            out_host[i].mvy_qpel = mv_data[i].mv[0].mvy;
            out_host[i].mb_cost  = mv_data[i].mbCost;
        }

        fns_.nvEncUnlockBitstream(encoder_, mv_buf_);
        fns_.nvEncUnmapInputResource(encoder_, map_in.mappedResource);
        fns_.nvEncUnmapInputResource(encoder_, map_ref.mappedResource);
    }

private:
    void * lib_ = nullptr;
    void * encoder_ = nullptr;
    NV_ENCODE_API_FUNCTION_LIST fns_{};
    NV_ENC_REGISTERED_PTR reg_in_ = nullptr;
    NV_ENC_REGISTERED_PTR reg_ref_ = nullptr;
    NV_ENC_OUTPUT_PTR mv_buf_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t pitch_ = 0;
};
#endif

static float run_attn_timing_ms(
    const half * d_q,
    const half * d_k,
    const half * d_v,
    const half * d_lw,
    half * d_out,
    int n_heads,
    int kv_len,
    int kv_stride,
    int iters,
    cudaStream_t stream)
{
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(nvenc_mekv::HEAD_DIM));
    // Warmup
    nvenc_mekv::mekv_decode_attention_kernel<<<n_heads, 128, 0, stream>>>(
        d_q, d_k, d_v, d_lw, kv_len, kv_stride, inv_sqrt_d, d_out);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        nvenc_mekv::mekv_decode_attention_kernel<<<n_heads, 128, 0, stream>>>(
            d_q, d_k, d_v, d_lw, kv_len, kv_stride, inv_sqrt_d, d_out);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return ms / static_cast<float>(iters);
}

} // namespace

int main(int argc, char ** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kv-len") == 0 && i + 1 < argc) cfg.kv_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-heads") == 0 && i + 1 < argc) cfg.n_heads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--compaction") == 0 && i + 1 < argc) cfg.compaction = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.attn_iters = atoi(argv[++i]);
    }

    CUDA_CHECK(cudaFree(0)); // Initialize primary CUDA context
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== Sync-Lattice ME-KV Hardware Benchmark ===\n");
    printf("GPU: %s (sm_%d%d, %.2f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // -------------------------------------------------------------------------
    // 1. Decode Attention Bandwidth Benchmark (Uncompacted vs log(c) Compacted)
    // -------------------------------------------------------------------------
    const int kv_len_full = cfg.kv_len;
    const int kv_len_comp = static_cast<int>(roundf(kv_len_full / cfg.compaction));
    const size_t q_elems  = static_cast<size_t>(cfg.n_heads) * nvenc_mekv::HEAD_DIM;
    const size_t kv_elems = static_cast<size_t>(cfg.n_heads) * kv_len_full * nvenc_mekv::HEAD_DIM;
    const size_t lw_elems = static_cast<size_t>(cfg.n_heads) * kv_len_full;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<half> h_q(q_elems);
    std::vector<half> h_k(kv_elems);
    std::vector<half> h_v(kv_elems);
    std::vector<half> h_lw(lw_elems);

    // Populate KV cache with exact repeated clusters so compacted+log(c) matches full attention!
    for (size_t i = 0; i < q_elems; ++i) h_q[i] = __float2half(dist(rng));
    std::vector<int> counts(kv_len_comp, 0);
    for (int j = 0; j < kv_len_full; ++j) counts[j % kv_len_comp]++;

    for (int h = 0; h < cfg.n_heads; ++h) {
        for (int j = 0; j < kv_len_comp; ++j) {
            const size_t base = (static_cast<size_t>(h) * kv_len_full + j) * nvenc_mekv::HEAD_DIM;
            for (int d = 0; d < nvenc_mekv::HEAD_DIM; ++d) {
                h_k[base + d] = __float2half(dist(rng));
                h_v[base + d] = __float2half(dist(rng));
            }
            h_lw[static_cast<size_t>(h) * kv_len_full + j] = __float2half(logf((float)counts[j]));
        }
        // Replicate into remaining full slots so full attention == compacted+log(c) mathematically
        for (int j = kv_len_comp; j < kv_len_full; ++j) {
            const int src = j % kv_len_comp;
            const size_t dst_b = (static_cast<size_t>(h) * kv_len_full + j) * nvenc_mekv::HEAD_DIM;
            const size_t src_b = (static_cast<size_t>(h) * kv_len_full + src) * nvenc_mekv::HEAD_DIM;
            memcpy(&h_k[dst_b], &h_k[src_b], nvenc_mekv::HEAD_DIM * sizeof(half));
            memcpy(&h_v[dst_b], &h_v[src_b], nvenc_mekv::HEAD_DIM * sizeof(half));
            h_lw[static_cast<size_t>(h) * kv_len_full + j] = __float2half(0.0f);
        }
    }

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_lw = nullptr;
    half *d_out_full = nullptr, *d_out_comp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lw, lw_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_full, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_comp, q_elems * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lw, h_lw.data(), lw_elems * sizeof(half), cudaMemcpyHostToDevice));

    cudaStream_t decode_stream;
    CUDA_CHECK(cudaStreamCreate(&decode_stream));

    const float ms_full = run_attn_timing_ms(
        d_q, d_k, d_v, nullptr, d_out_full, cfg.n_heads, kv_len_full, kv_len_full, cfg.attn_iters, decode_stream);
    const float ms_comp = run_attn_timing_ms(
        d_q, d_k, d_v, d_lw, d_out_comp, cfg.n_heads, kv_len_comp, kv_len_full, cfg.attn_iters, decode_stream);

    std::vector<half> h_of(q_elems), h_oc(q_elems);
    CUDA_CHECK(cudaMemcpy(h_of.data(), d_out_full, q_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oc.data(), d_out_comp, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

    double dot = 0.0, nf = 0.0, nc = 0.0, err2 = 0.0;
    for (size_t i = 0; i < q_elems; ++i) {
        double a = __half2float(h_of[i]);
        double b = __half2float(h_oc[i]);
        dot += a * b; nf += a * a; nc += b * b;
        err2 += (a - b) * (a - b);
    }
    const double cos_sim = dot / (sqrt(nf * nc) + 1e-12);
    const double rel_l2  = sqrt(err2 / (nf + 1e-12));

    const double full_gb = (2.0 * kv_elems * sizeof(half)) / (1024.0 * 1024.0 * 1024.0);
    const double comp_gb = full_gb * ((double)kv_len_comp / kv_len_full);
    printf("\n[1] Decode Attention Benchmark (n_heads=%d, head_dim=128):\n", cfg.n_heads);
    printf("  Uncompacted (%d tok): %.3f ms (%.1f GB/s effective)\n", kv_len_full, ms_full, full_gb / (ms_full * 1e-3));
    printf("  Compacted   (%d tok): %.3f ms (%.1f GB/s effective) -> %.2fx attention speedup\n",
           kv_len_comp, ms_comp, comp_gb / (ms_comp * 1e-3), ms_full / ms_comp);
    printf("  log(c) numerical parity: cosine=%.7f, rel_L2=%.6f\n", cos_sim, rel_l2);

    // -------------------------------------------------------------------------
    // 2. Real NVENC Hardware ME-Only Verification + Concurrent SM Overlap Test
    // -------------------------------------------------------------------------
#ifdef NVENC_MEKV_ENABLE_NVENC
    printf("\n[2] Hardware NVENC ME-Only Verification (Sync-Lattice 16x16 NV12):\n");
    CUcontext cu_ctx = nullptr;
    CU_CHECK(cuCtxGetCurrent(&cu_ctx));

    // 256-slot (16x16 MB = 256x256 px) single-head test for alignment lock & recall
    const uint32_t W = 256, H = 256;
    const size_t nv12_bytes = (size_t)W * H * 3 / 2;
    uint8_t *d_in_nv12 = nullptr, *d_ref_nv12 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in_nv12, nv12_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref_nv12, nv12_bytes));
    CUDA_CHECK(cudaMemset(d_in_nv12, 128, nv12_bytes));
    CUDA_CHECK(cudaMemset(d_ref_nv12, 128, nv12_bytes));

    // Pack first 256 reference keys & 256 input keys (where first 128 are shuffled near-duplicates of ref)
    std::vector<half> h_ref_k(256 * 128), h_in_k(256 * 128);
    std::vector<int> gt_src(256, -1);
    for (int i = 0; i < 256; ++i) {
        for (int d = 0; d < 128; ++d) h_ref_k[i * 128 + d] = __float2half(dist(rng));
    }
    for (int i = 0; i < 256; ++i) {
        if (i < 128) {
            // Place near-duplicate within +-3 MBs (+-48 px), comfortably inside H.264 NVENC ME range on GP104+
            int mr = i / 16, mc = i % 16;
            int dr = ((i * 5 + 1) % 7) - 3;
            int dc = ((i * 3 + 2) % 7) - 3;
            if (dr == 0 && dc == 0) dc = 1;
            int rr = mr + dr; if (rr < 0) rr = 0; if (rr > 15) rr = 15;
            int rc = mc + dc; if (rc < 0) rc = 0; if (rc > 15) rc = 15;
            int src = rr * 16 + rc;
            gt_src[i] = src;
            for (int d = 0; d < 128; ++d) {
                float v = __half2float(h_ref_k[src * 128 + d]) + 0.05f * dist(rng);
                h_in_k[i * 128 + d] = __float2half(v);
            }
        } else {
            for (int d = 0; d < 128; ++d) h_in_k[i * 128 + d] = __float2half(dist(rng));
        }
    }
    half *d_ref_k = nullptr, *d_in_k = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_k, h_ref_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_in_k, h_in_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_ref_k, h_ref_k.data(), h_ref_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_k, h_in_k.data(), h_in_k.size() * sizeof(half), cudaMemcpyHostToDevice));

    const float inv_scale_48 = 48.0f / 1.0f;
    nvenc_mekv::mekv_pack_keys_nv12_kernel<<<256, 256, 0, decode_stream>>>(
        d_ref_k, nullptr, 256, 16, inv_scale_48, d_ref_nv12, W);
    nvenc_mekv::mekv_pack_keys_nv12_kernel<<<256, 256, 0, decode_stream>>>(
        d_in_k, nullptr, 256, 16, inv_scale_48, d_in_nv12, W);
    CUDA_CHECK(cudaStreamSynchronize(decode_stream));

    NvencMeOnlySession me_sess(cu_ctx, W, H);
    me_sess.register_nv12_surfaces(d_in_nv12, d_ref_nv12, W);

    std::vector<nvenc_mekv::MeMvEntry> mvs;
    me_sess.run(mvs); // warmup

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < cfg.me_iters; ++it) me_sess.run(mvs);
    auto t1 = std::chrono::steady_clock::now();
    double me_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / cfg.me_iters;

    int aligned = 0, exact_hits = 0;
    for (int i = 0; i < 256; ++i) {
        int mr = i / 16, mc = i % 16;
        int ax = mc * 64 + mvs[i].mvx_qpel;
        int ay = mr * 64 + mvs[i].mvy_qpel;
        if ((ax & 63) == 0 && (ay & 63) == 0) {
            aligned++;
            int midx = (ay / 64) * 16 + (ax / 64);
            if (i < 128 && midx == gt_src[i]) exact_hits++;
        }
    }
    printf("  NVENC ME-only (256x256, 256 MBs): %.3f ms/frame | align_lock=%d/256 (%.1f%%) | dup_recall=%d/128 (%.1f%%)\n",
           me_ms, aligned, 100.0 * aligned / 256.0, exact_hits, 100.0 * exact_hits / 128.0);

    // Concurrent SM + NVENC overlap test: hammer NVENC on a background thread while measuring CUDA attention
    std::atomic<bool> stop_me{false};
    std::atomic<int> bg_frames{0};
    std::thread nvenc_worker([&]() {
        CU_CHECK(cuCtxSetCurrent(cu_ctx));
        std::vector<nvenc_mekv::MeMvEntry> bg_mvs;
        while (!stop_me.load(std::memory_order_relaxed)) {
            me_sess.run(bg_mvs);
            bg_frames.fetch_add(1, std::memory_order_relaxed);
        }
    });
    const float ms_comp_overlap = run_attn_timing_ms(
        d_q, d_k, d_v, d_lw, d_out_comp, cfg.n_heads, kv_len_comp, kv_len_full, cfg.attn_iters, decode_stream);
    stop_me.store(true, std::memory_order_relaxed);
    nvenc_worker.join();

    const float slowdown_pct = 100.0f * (ms_comp_overlap - ms_comp) / ms_comp;
    printf("  Concurrent SM + NVENC overlap: %.3f ms vs %.3f ms solo (%.2f%% SM delta while NVENC ran %d frames)\n",
           ms_comp_overlap, ms_comp, slowdown_pct, bg_frames.load());

    CUDA_CHECK(cudaFree(d_ref_k));
    CUDA_CHECK(cudaFree(d_in_k));
    CUDA_CHECK(cudaFree(d_in_nv12));
    CUDA_CHECK(cudaFree(d_ref_nv12));
#else
    printf("\n[2] Hardware NVENC ME-Only: skipped (compile with -DNVENC_MEKV_ENABLE_NVENC=1 and -I<NV_CODEC_SDK>/Interface).\n");
#endif

    CUDA_CHECK(cudaStreamDestroy(decode_stream));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_lw));
    CUDA_CHECK(cudaFree(d_out_full));
    CUDA_CHECK(cudaFree(d_out_comp));
    return 0;
}
