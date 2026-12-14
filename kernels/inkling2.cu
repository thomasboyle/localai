#include "inkling2.cuh"
#include "fusion.cuh"
#include "norm.cuh"

#include <initializer_list>

// GP104 (Pascal, sm_61) tuned Inkling 2 fused kernels.
// - Read-only loads go through __ldg (LDG.E.CI) on pre-Hopper / non-PDL builds so GP104's
//   48 KB/SM L1 texture cache absorbs reused inputs/weights; Hopper+ PDL builds fall back to
//   coherent loads after ggml_cuda_pdl_sync().
// - Branchless SFU fast-math (ex2.approx / rcp.approx) replaces slow Pascal libm tanhf/expf
//   (sm_90+ uses hardware tanh.approx.f32).
// - All hot-loop 64-bit / 32-bit integer divisions are eliminated or replaced with fastdiv.

template <typename T>
static __device__ __forceinline__ T inkling2_ldg(const T * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(GGML_CUDA_USE_PDL) || __CUDA_ARCH__ < GGML_CUDA_CC_HOPPER)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void inkling2_syncwarp() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __syncwarp();
#endif
}

static __device__ __forceinline__ float inkling2_expf(float x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __expf(x);
#else
    return expf(x);
#endif
}

static __device__ __forceinline__ float inkling2_fdiv(float a, float b) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __fdividef(a, b);
#else
    return a / b;
#endif
}

// Branchless fast tanh: exp(-2|x|) stays in [0, 1] for all finite/infinite x (no overflow/NaN).
// 2/(1 + e) - 1 folds (1 - e)/(1 + e) into a single FMA after rcp.approx (~2 ULP, <3e-7 max error).
// On Hopper+ uses native tanh.approx.f32.
static __device__ __forceinline__ float inkling2_tanhf(float x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const float ax = fabsf(x);
    const float e  = __expf(-2.0f * ax);
    const float t  = __fmaf_rn(2.0f, __fdividef(1.0f, 1.0f + e), -1.0f);
    return copysignf(t, x);
#else
    return tanhf(x);
#endif
}

static __device__ __forceinline__ float inkling2_situ_elem(
        float g, float u,
        float s0, float b0, float s1, float b1, float s2, float b2, float s3, float b3) {
    const float act = __fmaf_rn(s1, inkling2_tanhf(__fmaf_rn(s0, g, b0)), b1);
    const float sig = inkling2_fdiv(1.0f, 1.0f + inkling2_expf(-g));
    const float lin = __fmaf_rn(s3, inkling2_tanhf(__fmaf_rn(s2, u, b2)), b3);
    return __fmul_rn(__fmul_rn(act, sig), lin);
}

// =============================================================================
// 1. SITU: (s1*tanh(s0*g + b0) + b1) * sigmoid(g) * (s3*tanh(s2*u + b2) + b3)
// =============================================================================

// Fast 2D-strided vectorized path (covers Inkling 2 Mini merged gate_up: ne0=1152, g_s1=u_s1=2304).
// Streaming loads (*p) bypass GP104's 48 KB L1 cache because gate and up have zero reuse.
template <int VEC, int BLOCK_SIZE, bool EXACT_X>
static __global__ __launch_bounds__(BLOCK_SIZE) void situ_f32_2d(
        const float * gate, const float * up, float * dst,
        const int ne0_vec, const int64_t nrows, const int64_t g_s1_vec, const int64_t u_s1_vec,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    static_assert(VEC == 2 || VEC == 4, "situ_f32_2d: VEC must be 2 or 4");
    ggml_cuda_pdl_lc();
    const int iv = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (!EXACT_X && iv >= ne0_vec) {
        return;
    }

    if constexpr (VEC == 4) {
        const float4 * gate4 = (const float4 *) gate;
        const float4 * up4   = (const float4 *) up;
        float4       * dst4  = (float4 *)       dst;
        for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
            const float4 g = gate4[row * g_s1_vec + iv];
            const float4 u = up4  [row * u_s1_vec + iv];
            float4 o;
            o.x = inkling2_situ_elem(g.x, u.x, s0, b0, s1, b1, s2, b2, s3, b3);
            o.y = inkling2_situ_elem(g.y, u.y, s0, b0, s1, b1, s2, b2, s3, b3);
            o.z = inkling2_situ_elem(g.z, u.z, s0, b0, s1, b1, s2, b2, s3, b3);
            o.w = inkling2_situ_elem(g.w, u.w, s0, b0, s1, b1, s2, b2, s3, b3);
            dst4[row * ne0_vec + iv] = o;
        }
    } else {
        const float2 * gate2 = (const float2 *) gate;
        const float2 * up2   = (const float2 *) up;
        float2       * dst2  = (float2 *)       dst;
        for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
            const float2 g = gate2[row * g_s1_vec + iv];
            const float2 u = up2  [row * u_s1_vec + iv];
            float2 o;
            o.x = inkling2_situ_elem(g.x, u.x, s0, b0, s1, b1, s2, b2, s3, b3);
            o.y = inkling2_situ_elem(g.y, u.y, s0, b0, s1, b1, s2, b2, s3, b3);
            dst2[row * ne0_vec + iv] = o;
        }
    }
}

// General 4D-strided scalar fallback using 32-bit fast_div_modulo (no slow 64-bit div on Pascal).
static __global__ __launch_bounds__(256) void situ_f32_general(
        const float * gate, const float * up, float * dst,
        const int ne0, const uint3 ne1_fd, const uint3 ne2_fd, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3,
        const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const uint2   d1 = fast_div_modulo((uint32_t) row, ne1_fd);
        const uint2   d2 = fast_div_modulo(d1.x, ne2_fd);
        const int64_t i1 = d1.y;
        const int64_t i2 = d2.y;
        const int64_t i3 = d2.x;

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];
        dst[row*ne0 + i0] = inkling2_situ_elem(g, u, s0, b0, s1, b1, s2, b2, s3, b3);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t ne1   = gate->ne[1];
    const int64_t ne2   = gate->ne[2];
    const int64_t nrows = ggml_nrows(gate);
    const int64_t g_s1  = gate->nb[1]/sizeof(float);
    const int64_t g_s2  = gate->nb[2]/sizeof(float);
    const int64_t g_s3  = gate->nb[3]/sizeof(float);
    const int64_t u_s1  = up->nb[1]/sizeof(float);
    const int64_t u_s2  = up->nb[2]/sizeof(float);
    const int64_t u_s3  = up->nb[3]/sizeof(float);

    const bool linear_2d =
        (ne2 == 1 || (g_s2 == ne1 * g_s1 && u_s2 == ne1 * u_s1)) &&
        (gate->ne[3] == 1 || (g_s3 == ne2 * g_s2 && u_s3 == ne2 * u_s2));

    const bool aligned16 =
        (ne0 % 4 == 0) && (g_s1 % 4 == 0) && (u_s1 % 4 == 0) &&
        (((uintptr_t) gate->data | (uintptr_t) up->data | (uintptr_t) dst->data) % 16 == 0);
    const bool aligned8 =
        (ne0 % 2 == 0) && (g_s1 % 2 == 0) && (u_s1 % 2 == 0) &&
        (((uintptr_t) gate->data | (uintptr_t) up->data | (uintptr_t) dst->data) % 8 == 0);

    const int64_t gy = std::min<int64_t>(nrows, 65535);

    if (linear_2d && aligned16 && nrows >= 20) {
        // Spec-decode (T=3..7, nrows=24..56) and prefill (T>=8, nrows>=64): 128-bit float4 LDG/STG.
        // ne0=1152 -> n4=288 is an exact multiple of both 96 (3 warps) and 288 (9 warps).
        const int n4 = (int) (ne0 / 4);
        if (n4 % 288 == 0 && nrows >= 64) {
            constexpr int BS = 288;
            const dim3 grid(n4 / BS, (unsigned) gy, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(BS, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(situ_f32_2d<4, BS, true>, params,
                    (const float *) gate->data, (const float *) up->data, (float *) dst->data,
                    n4, nrows, g_s1 / 4, u_s1 / 4,
                    s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
            return;
        }
        if (n4 % 96 == 0) {
            constexpr int BS = 96;
            const dim3 grid(n4 / BS, (unsigned) gy, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(BS, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(situ_f32_2d<4, BS, true>, params,
                    (const float *) gate->data, (const float *) up->data, (float *) dst->data,
                    n4, nrows, g_s1 / 4, u_s1 / 4,
                    s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
            return;
        }
        constexpr int BS = 256;
        const dim3 grid((n4 + BS - 1) / BS, (unsigned) gy, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(BS, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(situ_f32_2d<4, BS, false>, params,
                (const float *) gate->data, (const float *) up->data, (float *) dst->data,
                n4, nrows, g_s1 / 4, u_s1 / 4,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        return;
    }

    if (linear_2d && aligned8) {
        // Decode (T=1..2, nrows=8..16): 64-bit float2 with BS=64 gives 9*8=72 blocks for ne0=1152,
        // saturating all 15/19/20 SMs of GP104 with zero tail waste.
        const int n2 = (int) (ne0 / 2);
        constexpr int BS = 64;
        const dim3 grid((n2 + BS - 1) / BS, (unsigned) gy, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(BS, 1, 1), 0, ctx.stream());
        if (n2 % BS == 0) {
            ggml_cuda_kernel_launch(situ_f32_2d<2, BS, true>, params,
                    (const float *) gate->data, (const float *) up->data, (float *) dst->data,
                    n2, nrows, g_s1 / 2, u_s1 / 2,
                    s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        } else {
            ggml_cuda_kernel_launch(situ_f32_2d<2, BS, false>, params,
                    (const float *) gate->data, (const float *) up->data, (float *) dst->data,
                    n2, nrows, g_s1 / 2, u_s1 / 2,
                    s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        }
        return;
    }

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, (unsigned) gy, 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32_general, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data,
            (int) ne0, init_fastdiv_values(ne1), init_fastdiv_values(ne2), nrows,
            g_s1, g_s2, g_s3, u_s1, u_s2, u_s3,
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

// =============================================================================
// 2. SHORT CONV: causal depthwise conv (+ dynamic per-head taps) + residual + state store
// =============================================================================

static __device__ __forceinline__ float4 short_conv_load_f4(const float * p, bool aligned16) {
    if (aligned16) {
        return inkling2_ldg((const float4 *) p);
    }
    return make_float4(inkling2_ldg(p), inkling2_ldg(p + 1), inkling2_ldg(p + 2), inkling2_ldg(p + 3));
}

// Specialized K == 4 decode fast path (Ts == 1, S == 1, kw == 1): 192 calls per decode token.
// One warp per block (32 blocks for C=1024, 72 blocks for C=2304 -> all 20 GP104 SMs active),
// zero loops, zero __syncthreads() (lockstep warp + __syncwarp), 100% coalesced past/state I/O
// staged through shared memory (stride 3 is coprime to 32 banks -> zero bank conflicts),
// and 128-bit LDG.E.CI for w and dyn.
template <bool has_dyn, bool has_res>
static __global__ __launch_bounds__(WARP_SIZE) void short_conv_f32_k4_dec(
        const ggml_cuda_short_conv_args a, const int head_dim_shift_or_dim, const bool w_a16, const bool d_a16) {
    ggml_cuda_pdl_lc();
    const int lane   = threadIdx.x;
    const int c_base = blockIdx.x * WARP_SIZE;
    const int c      = c_base + lane;

    __shared__ float s_buf[WARP_SIZE * 3];

    const bool full_warp  = (c_base + WARP_SIZE <= a.C);
    const bool smem_past  = full_warp && (a.past_s1 == 3);
    const bool smem_state = full_warp && (a.state_ch_s == 3);

    ggml_cuda_pdl_sync();

    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    if (smem_past) {
        const float * pb = a.past + (int64_t) c_base * 3;
        s_buf[lane]                 = pb[lane];
        s_buf[lane + WARP_SIZE]     = pb[lane + WARP_SIZE];
        s_buf[lane + 2 * WARP_SIZE] = pb[lane + 2 * WARP_SIZE];
        inkling2_syncwarp();
        x0 = s_buf[lane * 3 + 0];
        x1 = s_buf[lane * 3 + 1];
        x2 = s_buf[lane * 3 + 2];
        inkling2_syncwarp();
    } else if (c < a.C) {
        const float * pc = a.past + (int64_t) c * a.past_s1;
        x0 = pc[0];
        x1 = pc[1];
        x2 = pc[2];
    }

    if (c < a.C) {
        const float4 w = short_conv_load_f4(a.w + (int64_t) c * 4, w_a16);
        const float x3 = a.cur[c];

        float y = x0 * w.x;
        y = __fmaf_rn(x1, w.y, y);
        y = __fmaf_rn(x2, w.z, y);
        y = __fmaf_rn(x3, w.w, y);

        if constexpr (has_dyn) {
            const int h = head_dim_shift_or_dim >= 0 ? (c >> head_dim_shift_or_dim) : (c / (-head_dim_shift_or_dim));
            const float4 d = short_conv_load_f4(a.dyn + (int64_t) h * 4, d_a16);
            y = __fadd_rn(y, __fmul_rn(x3, d.x));
            y = __fadd_rn(y, __fmul_rn(x2, d.y));
            y = __fadd_rn(y, __fmul_rn(x1, d.z));
            y = __fadd_rn(y, __fmul_rn(x0, d.w));
        }

        float o = __fmaf_rn(a.scale, __fadd_rn(x3, y), a.bias);
        if constexpr (has_res) {
            o = __fadd_rn(a.res[c], o);
        }
        a.dst[c] = o;

        if (smem_state) {
            s_buf[lane * 3 + 0] = x1;
            s_buf[lane * 3 + 1] = x2;
            s_buf[lane * 3 + 2] = x3;
        } else {
            float * st = a.state + (int64_t) c * a.state_ch_s;
            st[0] = x1;
            st[1] = x2;
            st[2] = x3;
        }
    }

    if (smem_state) {
        inkling2_syncwarp();
        float * sb = a.state + (int64_t) c_base * 3;
        sb[lane]                 = s_buf[lane];
        sb[lane + WARP_SIZE]     = s_buf[lane + WARP_SIZE];
        sb[lane + 2 * WARP_SIZE] = s_buf[lane + 2 * WARP_SIZE];
    }
}

template <int BLOCK_SIZE>
static __device__ __forceinline__ void short_conv_sync_blk() {
    if constexpr (BLOCK_SIZE == WARP_SIZE) {
        inkling2_syncwarp();
    } else {
        __syncthreads();
    }
}

template <bool has_dyn, bool has_res>
static __device__ __forceinline__ void short_conv_k4_v4_step(
        const ggml_cuda_short_conv_args & a, int64_t t, int ts, int c4, int C4, int head_off, bool d_a16,
        const float4 * xc4, const float4 * res4, float4 * dst4,
        const float4 & w0, const float4 & w1, const float4 & w2, const float4 & w3,
        float4 & x0, float4 & x1, float4 & x2) {
    const float4 x3 = xc4[(int64_t) ts * C4];

    float yx = __fmaf_rn(x3.x, w3.x, __fmaf_rn(x2.x, w2.x, __fmaf_rn(x1.x, w1.x, x0.x * w0.x)));
    float yy = __fmaf_rn(x3.y, w3.y, __fmaf_rn(x2.y, w2.y, __fmaf_rn(x1.y, w1.y, x0.y * w0.y)));
    float yz = __fmaf_rn(x3.z, w3.z, __fmaf_rn(x2.z, w2.z, __fmaf_rn(x1.z, w1.z, x0.z * w0.z)));
    float yw = __fmaf_rn(x3.w, w3.w, __fmaf_rn(x2.w, w2.w, __fmaf_rn(x1.w, w1.w, x0.w * w0.w)));

    if constexpr (has_dyn) {
        const float4 d = short_conv_load_f4(a.dyn + t * a.dyn_s1 + head_off, d_a16);
        yx = __fadd_rn(yx, __fmul_rn(x3.x, d.x));
        yx = __fadd_rn(yx, __fmul_rn(x2.x, d.y));
        yx = __fadd_rn(yx, __fmul_rn(x1.x, d.z));
        yx = __fadd_rn(yx, __fmul_rn(x0.x, d.w));

        yy = __fadd_rn(yy, __fmul_rn(x3.y, d.x));
        yy = __fadd_rn(yy, __fmul_rn(x2.y, d.y));
        yy = __fadd_rn(yy, __fmul_rn(x1.y, d.z));
        yy = __fadd_rn(yy, __fmul_rn(x0.y, d.w));

        yz = __fadd_rn(yz, __fmul_rn(x3.z, d.x));
        yz = __fadd_rn(yz, __fmul_rn(x2.z, d.y));
        yz = __fadd_rn(yz, __fmul_rn(x1.z, d.z));
        yz = __fadd_rn(yz, __fmul_rn(x0.z, d.w));

        yw = __fadd_rn(yw, __fmul_rn(x3.w, d.x));
        yw = __fadd_rn(yw, __fmul_rn(x2.w, d.y));
        yw = __fadd_rn(yw, __fmul_rn(x1.w, d.z));
        yw = __fadd_rn(yw, __fmul_rn(x0.w, d.w));
    }

    float ox = __fmaf_rn(a.scale, __fadd_rn(x3.x, yx), a.bias);
    float oy = __fmaf_rn(a.scale, __fadd_rn(x3.y, yy), a.bias);
    float oz = __fmaf_rn(a.scale, __fadd_rn(x3.z, yz), a.bias);
    float ow = __fmaf_rn(a.scale, __fadd_rn(x3.w, yw), a.bias);
    if constexpr (has_res) {
        const float4 rv = res4[t * C4 + c4];
        ox = __fadd_rn(rv.x, ox);
        oy = __fadd_rn(rv.y, oy);
        oz = __fadd_rn(rv.z, oz);
        ow = __fadd_rn(rv.w, ow);
    }
    dst4[t * C4 + c4] = make_float4(ox, oy, oz, ow);

    x0 = x1;
    x1 = x2;
    x2 = x3;
}

// Specialized K == 4 multi-token single-channel kernel:
// - Used for speculative decode (Ts=2..8, block_size=WARP_SIZE -> fills all 20 SMs, zero barriers)
// - Also used for unaligned / odd-C prefill (block_size=128) and cur_in_place runs.
template <int BLOCK_SIZE, bool has_dyn, bool has_res>
static __global__ __launch_bounds__(BLOCK_SIZE) void short_conv_f32_k4(
        const ggml_cuda_short_conv_args a, const int eff_run, const int n_runs, const uint3 n_runs_fd,
        const int head_dim_shift_or_dim, const bool w_a16, const bool d_a16) {
    ggml_cuda_pdl_lc();
    const int tid    = threadIdx.x;
    const int c_base = blockIdx.x * BLOCK_SIZE;
    const int c      = c_base + tid;

    __shared__ float s_buf[BLOCK_SIZE * 3];

    const bool full_blk   = (c_base + BLOCK_SIZE <= a.C);
    const bool smem_past  = full_blk && (a.past_s1 == 3);
    const bool smem_state = full_blk && (a.state_ch_s == 3);

    ggml_cuda_pdl_sync();

    float4 w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int head_off = 0;
    if (c < a.C) {
        w = short_conv_load_f4(a.w + (int64_t) c * 4, w_a16);
        if constexpr (has_dyn) {
            const int h = head_dim_shift_or_dim >= 0 ? (c >> head_dim_shift_or_dim) : (c / (-head_dim_shift_or_dim));
            head_off = h * 4;
        }
    }

    const int total_runs = a.S * n_runs;
    for (int r = blockIdx.y; r < total_runs; r += gridDim.y) {
        int s, run_idx;
        if (n_runs == 1) {
            s       = r;
            run_idx = 0;
        } else {
            const uint2 dm = fast_div_modulo((uint32_t) r, n_runs_fd);
            s       = (int) dm.x;
            run_idx = (int) dm.y;
        }
        const int t0 = run_idx * eff_run;
        const int t1 = min(t0 + eff_run, a.Ts);

        const float * xc = a.cur + (int64_t) s * a.Ts * a.C + c;

        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
        if (t0 >= 3) {
            if (c < a.C) {
                x0 = xc[(int64_t) (t0 - 3) * a.C];
                x1 = xc[(int64_t) (t0 - 2) * a.C];
                x2 = xc[(int64_t) (t0 - 1) * a.C];
            }
        } else if (smem_past) {
            const float * pb = a.past + (int64_t) c_base * 3 + (int64_t) s * a.past_s2;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                s_buf[j * BLOCK_SIZE + tid] = pb[j * BLOCK_SIZE + tid];
            }
            short_conv_sync_blk<BLOCK_SIZE>();
            const float p0 = s_buf[tid * 3 + 0];
            const float p1 = s_buf[tid * 3 + 1];
            const float p2 = s_buf[tid * 3 + 2];
            short_conv_sync_blk<BLOCK_SIZE>();
            if (t0 == 0) {
                x0 = p0; x1 = p1; x2 = p2;
            } else if (t0 == 1) {
                x0 = p1; x1 = p2; x2 = xc[0];
            } else { // t0 == 2
                x0 = p2; x1 = xc[0]; x2 = xc[a.C];
            }
        } else if (c < a.C) {
            const float * pc = a.past + (int64_t) c * a.past_s1 + (int64_t) s * a.past_s2;
            if (t0 == 0) {
                x0 = pc[0]; x1 = pc[1]; x2 = pc[2];
            } else if (t0 == 1) {
                x0 = pc[1]; x1 = pc[2]; x2 = xc[0];
            } else {
                x0 = pc[2]; x1 = xc[0]; x2 = xc[a.C];
            }
        }

        const int state_start = a.Ts - a.kw;
        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s * a.Ts + ts;

            if (c < a.C) {
                const float x3 = xc[(int64_t) ts * a.C];

                float y = x0 * w.x;
                y = __fmaf_rn(x1, w.y, y);
                y = __fmaf_rn(x2, w.z, y);
                y = __fmaf_rn(x3, w.w, y);

                if constexpr (has_dyn) {
                    const float4 d = short_conv_load_f4(a.dyn + t * a.dyn_s1 + head_off, d_a16);
                    y = __fadd_rn(y, __fmul_rn(x3, d.x));
                    y = __fadd_rn(y, __fmul_rn(x2, d.y));
                    y = __fadd_rn(y, __fmul_rn(x1, d.z));
                    y = __fadd_rn(y, __fmul_rn(x0, d.w));
                }

                float o = __fmaf_rn(a.scale, __fadd_rn(x3, y), a.bias);
                if constexpr (has_res) {
                    o = __fadd_rn(a.res[t * a.C + c], o);
                }
                a.dst[t * a.C + c] = o;

                x0 = x1;
                x1 = x2;
                x2 = x3;
            }

            if (ts >= state_start) {
                if (smem_state) {
                    s_buf[tid * 3 + 0] = x0;
                    s_buf[tid * 3 + 1] = x1;
                    s_buf[tid * 3 + 2] = x2;
                    short_conv_sync_blk<BLOCK_SIZE>();
                    float * sb = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) c_base * 3 + (int64_t) s * a.state_seq_s;
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        sb[j * BLOCK_SIZE + tid] = s_buf[j * BLOCK_SIZE + tid];
                    }
                    if (ts + 1 < t1 || r + (int) gridDim.y < total_runs) {
                        short_conv_sync_blk<BLOCK_SIZE>();
                    }
                } else if (c < a.C) {
                    float * st = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) c * a.state_ch_s + (int64_t) s * a.state_seq_s;
                    st[0] = x0;
                    st[1] = x1;
                    st[2] = x2;
                }
            }
        }
    }
}

// Specialized K == 4 prefill kernel: 4 adjacent channels per thread (128-bit float4 LDG.128/STG.128
// on cur/res/dst, BS=64 -> 4 exact blocks for C=1024, 9 exact blocks for C=2304), tiled across
// eff_run (16..32) consecutive tokens in registers.
// - Cuts redundant cur reads by ~3.7x, w reads by up to 32x, dyn reads by 4x, mem instrs by 4x.
// - Hoists the state-store check outside the token loop so ~94% of prefill tiles run branch-free.
template <bool has_dyn, bool has_res>
static __global__ __launch_bounds__(64) void short_conv_f32_k4_prefill_v4(
        const ggml_cuda_short_conv_args a, const int eff_run, const int n_runs, const uint3 n_runs_fd,
        const int head_dim_shift_or_dim, const bool w_a16, const bool d_a16) {
    ggml_cuda_pdl_lc();
    constexpr int BS = 64;
    const int tid    = threadIdx.x;
    const int c4     = blockIdx.x * BS + tid;
    const int C4     = a.C / 4;
    const int c_base = blockIdx.x * (BS * 4);
    const int c      = c4 * 4;

    __shared__ float s_buf[BS * 12]; // 3 KB: 256 channels * 3 floats

    const bool full_blk   = (c_base + BS * 4 <= a.C);
    const bool smem_past  = full_blk && (a.past_s1 == 3);
    const bool smem_state = full_blk && (a.state_ch_s == 3);

    ggml_cuda_pdl_sync();

    float4 w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int head_off = 0;
    if (c4 < C4) {
        // Load weights via __ldg (pinned in GP104's 48 KB L1 across all runs), transposed by tap lag
        // so w0..w3 hold tap 0..3 for the 4 adjacent channels (.x, .y, .z, .w).
        const float4 wa = short_conv_load_f4(a.w + (int64_t) (c + 0) * 4, w_a16);
        const float4 wb = short_conv_load_f4(a.w + (int64_t) (c + 1) * 4, w_a16);
        const float4 wc = short_conv_load_f4(a.w + (int64_t) (c + 2) * 4, w_a16);
        const float4 wd = short_conv_load_f4(a.w + (int64_t) (c + 3) * 4, w_a16);
        w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
        w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
        w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
        w3 = make_float4(wa.w, wb.w, wc.w, wd.w);
        if constexpr (has_dyn) {
            // Caller guarantees head_dim % 4 == 0, so all 4 channels share the exact same head.
            const int h = head_dim_shift_or_dim >= 0 ? (c >> head_dim_shift_or_dim) : (c / (-head_dim_shift_or_dim));
            head_off = h * 4;
        }
    }

    const float4 * cur4 = (const float4 *) a.cur;
    const float4 * res4 = (const float4 *) a.res;
    float4       * dst4 = (float4 *)       a.dst;

    const int total_runs  = a.S * n_runs;
    const int state_start = a.Ts - a.kw;
    for (int r = blockIdx.y; r < total_runs; r += gridDim.y) {
        int s, run_idx;
        if (n_runs == 1) {
            s       = r;
            run_idx = 0;
        } else {
            const uint2 dm = fast_div_modulo((uint32_t) r, n_runs_fd);
            s       = (int) dm.x;
            run_idx = (int) dm.y;
        }
        const int t0 = run_idx * eff_run;
        const int t1 = min(t0 + eff_run, a.Ts);

        const float4 * xc4 = cur4 + (int64_t) s * a.Ts * C4 + c4;

        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t0 >= 3) {
            if (c4 < C4) {
                x0 = xc4[(int64_t) (t0 - 3) * C4];
                x1 = xc4[(int64_t) (t0 - 2) * C4];
                x2 = xc4[(int64_t) (t0 - 1) * C4];
            }
        } else if (smem_past) {
            const float * pb = a.past + (int64_t) c_base * 3 + (int64_t) s * a.past_s2;
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                s_buf[j * BS + tid] = pb[j * BS + tid];
            }
            __syncthreads();
            const float4 p0 = make_float4(s_buf[tid*12 + 0], s_buf[tid*12 + 3], s_buf[tid*12 + 6], s_buf[tid*12 + 9]);
            const float4 p1 = make_float4(s_buf[tid*12 + 1], s_buf[tid*12 + 4], s_buf[tid*12 + 7], s_buf[tid*12 + 10]);
            const float4 p2 = make_float4(s_buf[tid*12 + 2], s_buf[tid*12 + 5], s_buf[tid*12 + 8], s_buf[tid*12 + 11]);
            __syncthreads();
            if (t0 == 0) {
                x0 = p0; x1 = p1; x2 = p2;
            } else if (t0 == 1) {
                x0 = p1; x1 = p2; x2 = xc4[0];
            } else {
                x0 = p2; x1 = xc4[0]; x2 = xc4[C4];
            }
        } else if (c4 < C4) {
            const float * pa = a.past + (int64_t) (c + 0) * a.past_s1 + (int64_t) s * a.past_s2;
            const float * pb = a.past + (int64_t) (c + 1) * a.past_s1 + (int64_t) s * a.past_s2;
            const float * pc = a.past + (int64_t) (c + 2) * a.past_s1 + (int64_t) s * a.past_s2;
            const float * pd = a.past + (int64_t) (c + 3) * a.past_s1 + (int64_t) s * a.past_s2;
            const float4 p0 = make_float4(pa[0], pb[0], pc[0], pd[0]);
            const float4 p1 = make_float4(pa[1], pb[1], pc[1], pd[1]);
            const float4 p2 = make_float4(pa[2], pb[2], pc[2], pd[2]);
            if (t0 == 0) {
                x0 = p0; x1 = p1; x2 = p2;
            } else if (t0 == 1) {
                x0 = p1; x1 = p2; x2 = xc4[0];
            } else {
                x0 = p2; x1 = xc4[0]; x2 = xc4[C4];
            }
        }

        if (t1 <= state_start) {
            // Fast branch-free interior prefill tile (~94% of all prefill blocks).
            if (c4 < C4) {
                const int64_t t_base = (int64_t) s * a.Ts;
#pragma unroll 4
                for (int ts = t0; ts < t1; ++ts) {
                    short_conv_k4_v4_step<has_dyn, has_res>(a, t_base + ts, ts, c4, C4, head_off, d_a16, xc4, res4, dst4, w0, w1, w2, w3, x0, x1, x2);
                }
            }
        } else {
            const int64_t t_base = (int64_t) s * a.Ts;
            for (int ts = t0; ts < t1; ++ts) {
                if (c4 < C4) {
                    short_conv_k4_v4_step<has_dyn, has_res>(a, t_base + ts, ts, c4, C4, head_off, d_a16, xc4, res4, dst4, w0, w1, w2, w3, x0, x1, x2);
                }
                if (ts >= state_start) {
                    if (smem_state) {
                        s_buf[tid*12 + 0]  = x0.x; s_buf[tid*12 + 1]  = x1.x; s_buf[tid*12 + 2]  = x2.x;
                        s_buf[tid*12 + 3]  = x0.y; s_buf[tid*12 + 4]  = x1.y; s_buf[tid*12 + 5]  = x2.y;
                        s_buf[tid*12 + 6]  = x0.z; s_buf[tid*12 + 7]  = x1.z; s_buf[tid*12 + 8]  = x2.z;
                        s_buf[tid*12 + 9]  = x0.w; s_buf[tid*12 + 10] = x1.w; s_buf[tid*12 + 11] = x2.w;
                        __syncthreads();
                        float * sb = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) c_base * 3 + (int64_t) s * a.state_seq_s;
#pragma unroll
                        for (int j = 0; j < 12; ++j) {
                            sb[j * BS + tid] = s_buf[j * BS + tid];
                        }
                        if (ts + 1 < t1 || r + (int) gridDim.y < total_runs) {
                            __syncthreads();
                        }
                    } else if (c4 < C4) {
                        float * st0 = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) (c + 0) * a.state_ch_s + (int64_t) s * a.state_seq_s;
                        float * st1 = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) (c + 1) * a.state_ch_s + (int64_t) s * a.state_seq_s;
                        float * st2 = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) (c + 2) * a.state_ch_s + (int64_t) s * a.state_seq_s;
                        float * st3 = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s + (int64_t) (c + 3) * a.state_ch_s + (int64_t) s * a.state_seq_s;
                        st0[0] = x0.x; st0[1] = x1.x; st0[2] = x2.x;
                        st1[0] = x0.y; st1[1] = x1.y; st1[2] = x2.y;
                        st2[0] = x0.z; st2[1] = x1.z; st2[2] = x2.z;
                        st3[0] = x0.w; st3[1] = x1.w; st3[2] = x2.w;
                    }
                }
            }
        }
    }
}

// General K in [2, GGML_CUDA_SHORT_CONV_MAX_K] fallback with prefill run-tiling, fast_div_modulo,
// hoisted head offset, and read-only cache loads for w and dyn.
template <bool has_dyn, bool has_res>
static __global__ __launch_bounds__(128) void short_conv_f32_general(
        const ggml_cuda_short_conv_args a, const int eff_run, const int n_runs, const uint3 n_runs_fd) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? inkling2_ldg(a.w + (int64_t) c*K + m - (M - K)) : 0.0f;
    }

    const int head_off = has_dyn ? (c / (a.C / a.n_heads)) * K : 0;

    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        int s, run_idx;
        if (n_runs == 1) {
            s       = r;
            run_idx = 0;
        } else {
            const uint2 dm = fast_div_modulo((uint32_t) r, n_runs_fd);
            s       = (int) dm.x;
            run_idx = (int) dm.y;
        }
        const int t0 = run_idx * eff_run;
        const int t1 = min(t0 + eff_run, a.Ts);

        const float * pc = a.past + (int64_t) c*a.past_s1 + (int64_t) s*a.past_s2;
        const float * xc = a.cur  + (int64_t) s*a.Ts*a.C + c;

        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + head_off;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], inkling2_ldg(d + lag)));
                    }
                }
            }

            float o = __fmaf_rn(a.scale, __fadd_rn(x[M - 1], y), a.bias);
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (int64_t) (a.Ts - 1 - ts)*a.state_slot_s + (int64_t) c*a.state_ch_s + (int64_t) s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

static int inkling2_head_dim_param(int C, int n_heads) {
    if (n_heads <= 0) {
        return 0;
    }
    const int hd = C / n_heads;
    if (hd > 0 && (hd & (hd - 1)) == 0) {
        int shift = 0;
        while ((1 << shift) < hd) {
            ++shift;
        }
        return shift; // non-negative -> bitshift
    }
    return -hd; // negative -> integer division by hd
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    // When a.run == 1 and Ts > 8, fusion.cu has guaranteed cur/dst/past/state are disjoint,
    // so we tile Ts into register-sliding runs (up to 32 tokens/thread) while keeping >= 160
    // blocks to saturate all 20 GP104 SMs.
    auto compute_eff_run = [&](int grid_x) -> int {
        if (a.run != 1 || a.Ts <= 8) {
            return a.run;
        }
        const int target_blocks = 160;
        const int min_runs      = std::max(1, (target_blocks + grid_x * a.S - 1) / (grid_x * a.S));
        return std::min(32, std::max(1, a.Ts / min_runs));
    };

    if (a.K == 4) {
        const int  hd_param = a.dyn ? inkling2_head_dim_param(a.C, a.n_heads) : 0;
        const bool w_a16    = ((uintptr_t) a.w % 16 == 0);
        const bool d_a16    = a.dyn && ((uintptr_t) a.dyn % 16 == 0) && (a.dyn_s1 % 4 == 0);

        // Fast path 1: decode (Ts == 1, S == 1, kw == 1) -> 1 warp/block, zero barriers, all 20 SMs active
        if (a.Ts == 1 && a.S == 1 && a.kw == 1) {
            const dim3 grid((a.C + WARP_SIZE - 1) / WARP_SIZE, 1, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(WARP_SIZE, 1, 1), 0, ctx.stream());
            if (a.dyn) {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4_dec<true,  true>,  params, a, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4_dec<true,  false>, params, a, hd_param, w_a16, d_a16);
            } else {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4_dec<false, true>,  params, a, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4_dec<false, false>, params, a, hd_param, w_a16, d_a16);
            }
            return;
        }

        // Fast path 2: prefill with float4 (4 channels/thread, BS=64) when aligned and enough blocks to saturate GP104
        const bool v4_ok =
            (a.run == 1 && a.Ts > 8) &&
            (a.C % 4 == 0) &&
            (!a.dyn || ((a.C / a.n_heads) % 4 == 0)) &&
            (((uintptr_t) a.cur | (uintptr_t) a.dst | (a.res ? (uintptr_t) a.res : 0)) % 16 == 0);
        if (v4_ok) {
            const int gx      = ((a.C / 4) + 63) / 64;
            const int eff_run = compute_eff_run(gx);
            const int n_runs  = (a.Ts + eff_run - 1) / eff_run;
            if (gx * a.S * n_runs >= 64) {
                const uint3 n_runs_fd = init_fastdiv_values(n_runs);
                const dim3 grid(gx, std::min(a.S * n_runs, 65535), 1);
                const ggml_cuda_kernel_launch_params params(grid, dim3(64, 1, 1), 0, ctx.stream());
                if (a.dyn) {
                    if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4_prefill_v4<true,  true>,  params, a, eff_run, n_runs, n_runs_fd, hd_param, w_a16, d_a16);
                    else       ggml_cuda_kernel_launch(short_conv_f32_k4_prefill_v4<true,  false>, params, a, eff_run, n_runs, n_runs_fd, hd_param, w_a16, d_a16);
                } else {
                    if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4_prefill_v4<false, true>,  params, a, eff_run, n_runs, n_runs_fd, hd_param, w_a16, d_a16);
                    else       ggml_cuda_kernel_launch(short_conv_f32_k4_prefill_v4<false, false>, params, a, eff_run, n_runs, n_runs_fd, hd_param, w_a16, d_a16);
                }
                return;
            }
        }

        // Fast path 3: K == 4 spec-decode / small-batch / in-place (1 warp/block when few runs, 128 threads otherwise)
        const int gx128     = (a.C + 127) / 128;
        const int eff_run   = compute_eff_run(gx128);
        const int n_runs    = (a.Ts + eff_run - 1) / eff_run;
        const uint3 nr_fd   = init_fastdiv_values(n_runs);
        if (a.S * n_runs <= 4) {
            const dim3 grid((a.C + WARP_SIZE - 1) / WARP_SIZE, a.S * n_runs, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(WARP_SIZE, 1, 1), 0, ctx.stream());
            if (a.dyn) {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4<WARP_SIZE, true,  true>,  params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4<WARP_SIZE, true,  false>, params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
            } else {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4<WARP_SIZE, false, true>,  params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4<WARP_SIZE, false, false>, params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
            }
        } else {
            const dim3 grid(gx128, std::min(a.S * n_runs, 65535), 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(128, 1, 1), 0, ctx.stream());
            if (a.dyn) {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4<128, true,  true>,  params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4<128, true,  false>, params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
            } else {
                if (a.res) ggml_cuda_kernel_launch(short_conv_f32_k4<128, false, true>,  params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
                else       ggml_cuda_kernel_launch(short_conv_f32_k4<128, false, false>, params, a, eff_run, n_runs, nr_fd, hd_param, w_a16, d_a16);
            }
        }
        return;
    }

    const int  block_size = 128;
    const int  gx         = (a.C + block_size - 1) / block_size;
    const int  eff_run    = compute_eff_run(gx);
    const int  n_runs     = (a.Ts + eff_run - 1) / eff_run;
    const uint3 nr_fd     = init_fastdiv_values(n_runs);
    const dim3 grid(gx, std::min(a.S * n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) ggml_cuda_kernel_launch(short_conv_f32_general<true,  true>,  params, a, eff_run, n_runs, nr_fd);
        else       ggml_cuda_kernel_launch(short_conv_f32_general<true,  false>, params, a, eff_run, n_runs, nr_fd);
    } else {
        if (a.res) ggml_cuda_kernel_launch(short_conv_f32_general<false, true>,  params, a, eff_run, n_runs, nr_fd);
        else       ggml_cuda_kernel_launch(short_conv_f32_general<false, false>, params, a, eff_run, n_runs, nr_fd);
    }
}

// =============================================================================
// 3. DEPTH MIX: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states
// =============================================================================

template <int B_FIXED>
static __device__ __forceinline__ float depth_mix_eval_el(
        const float * pq, float xc_el, float s0_el, float s1_el, float s2_el, float s3_el) {
    float acc = pq[B_FIXED] * xc_el;
    if constexpr (B_FIXED >= 1) acc = __fmaf_rn(pq[0], s0_el, acc);
    if constexpr (B_FIXED >= 2) acc = __fmaf_rn(pq[1], s1_el, acc);
    if constexpr (B_FIXED >= 3) acc = __fmaf_rn(pq[2], s2_el, acc);
    if constexpr (B_FIXED >= 4) acc = __fmaf_rn(pq[3], s3_el, acc);
    return acc;
}

// Single-pass register-resident multi-Q kernel (covers 100% of Inkling 2 Mini: n=2304, B=1..4, Q=1/3/4).
// - One block per token handles ALL Q queries simultaneously.
// - Reads stack[0..B-1] and cur from VRAM ONCE (2x-8x less DRAM traffic vs 2*Q passes).
// - Holds stack and cur in registers across the reduction (zero shared memory for states).
// - Warp 0 alone performs final sum and softmax (zero SFU contention, zero bank conflicts).
// - Writes dst [Q, n, T] using 100% coalesced 128-bit float4 stores for ALL Q in {1, 2, 3, 4}.
template <int BLOCK_SIZE, int B_FIXED, int Q_FIXED, bool EXACT_N>
static __global__ __launch_bounds__(BLOCK_SIZE, 2) void depth_mix_f32_reg(
        const float * stack, const float * cur, const float * query, float * dst,
        const int n, const int64_t stack_s1, const int64_t stack_s2,
        const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int NW    = BLOCK_SIZE / WARP_SIZE;
    constexpr int N_DOT = Q_FIXED * (B_FIXED + 1);

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int i    = tid * 4;
    const bool active = EXACT_N || (i < n);

    const float * st = stack + t * stack_s2;
    const float * xc = cur   + t * cur_s1;

    __shared__ float s_acc[NW][N_DOT + 1]; // [warp][q*(B+1) + r], last col = cur sum-of-squares
    __shared__ float s_p[Q_FIXED][B_FIXED + 1];

    ggml_cuda_pdl_sync();

    float4 sv[B_FIXED];
    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        // Streaming loads (*p) bypass GP104's 48 KB L1 cache because stack and cur are read once
        // into registers, keeping query (loaded via __ldg below) 100% pinned in L1 across all T tokens.
#pragma unroll
        for (int r = 0; r < B_FIXED; ++r) {
            sv[r] = *(const float4 *) (st + r * stack_s1 + i);
        }
        xv = *(const float4 *) (xc + i);
    } else {
#pragma unroll
        for (int r = 0; r < B_FIXED; ++r) {
            sv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if (norm_cur) {
        float ss = xv.x * xv.x;
        ss = __fmaf_rn(xv.y, xv.y, ss);
        ss = __fmaf_rn(xv.z, xv.z, ss);
        ss = __fmaf_rn(xv.w, xv.w, ss);
        ss = warp_reduce_sum<WARP_SIZE, true>(ss);
        if (lane == 0) {
            s_acc[warp][N_DOT] = ss;
        }
    }

    // Reduce one query at a time so dot-product accumulators don't stay live across queries.
#pragma unroll
    for (int q = 0; q < Q_FIXED; ++q) {
        const float4 qv = active ? inkling2_ldg((const float4 *) (query + q * query_s1 + i))
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < B_FIXED; ++r) {
            float d = sv[r].x * qv.x;
            d = __fmaf_rn(sv[r].y, qv.y, d);
            d = __fmaf_rn(sv[r].z, qv.z, d);
            d = __fmaf_rn(sv[r].w, qv.w, d);
            d = warp_reduce_sum<WARP_SIZE, true>(d);
            if (lane == 0) {
                s_acc[warp][q * (B_FIXED + 1) + r] = d;
            }
        }
        float dc = xv.x * qv.x;
        dc = __fmaf_rn(xv.y, qv.y, dc);
        dc = __fmaf_rn(xv.z, qv.z, dc);
        dc = __fmaf_rn(xv.w, qv.w, dc);
        dc = warp_reduce_sum<WARP_SIZE, true>(dc);
        if (lane == 0) {
            s_acc[warp][q * (B_FIXED + 1) + B_FIXED] = dc;
        }
    }

    __syncthreads();

    // Warp 0 reduces all (N_DOT + 1 <= 21) columns in parallel using 2-way accumulation (halving
    // FADD dependency latency on Pascal), then computes softmax for all Q queries in parallel.
    if (warp == 0) {
        static_assert(N_DOT + 1 <= WARP_SIZE, "depth_mix_f32_reg: N_DOT + 1 must fit in one warp");
        if (lane < N_DOT || (norm_cur && lane == N_DOT)) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int w = 0; w + 1 < NW; w += 2) {
                s0 += s_acc[w][lane];
                s1 += s_acc[w + 1][lane];
            }
            if constexpr (NW % 2 == 1) {
                s0 += s_acc[NW - 1][lane];
            }
            s_acc[0][lane] = s0 + s1;
        }
        inkling2_syncwarp();

        if (lane < Q_FIXED) {
            const int q = lane;
            const float sc = norm_cur ? rsqrtf(s_acc[0][N_DOT] / (float) n + eps) : 1.0f;

            float vals[B_FIXED + 1];
            vals[B_FIXED] = scale * (sc * s_acc[0][q * (B_FIXED + 1) + B_FIXED]);
            float mx = vals[B_FIXED];
#pragma unroll
            for (int r = 0; r < B_FIXED; ++r) {
                vals[r] = scale * s_acc[0][q * (B_FIXED + 1) + r];
                mx = fmaxf(mx, vals[r]);
            }

            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < B_FIXED; ++r) {
                vals[r] = inkling2_expf(vals[r] - mx);
                sum += vals[r];
            }
            const float p_cur = inkling2_expf(vals[B_FIXED] - mx);
            sum += p_cur;

            const float inv = inkling2_fdiv(1.0f, sum);
#pragma unroll
            for (int r = 0; r < B_FIXED; ++r) {
                s_p[q][r] = vals[r] * inv;
            }
            s_p[q][B_FIXED] = p_cur * inv * sc;
        }
    }

    __syncthreads();

    if (!active) {
        return;
    }

    // Pass 2: combine in registers and write coalesced 128-bit float4s to dst [Q, n, T].
    // For Q==4, stream one element (.x/.y/.z/.w) at a time so only 4 output registers stay live (vs 16).
    float4 * dst4 = (float4 *) (dst + ((int64_t) t * n + i) * Q_FIXED);
    if constexpr (Q_FIXED == 4) {
        const float s0x = sv[0].x, s0y = sv[0].y, s0z = sv[0].z, s0w = sv[0].w;
        const float s1x = B_FIXED >= 2 ? sv[1 < B_FIXED ? 1 : 0].x : 0.0f;
        const float s1y = B_FIXED >= 2 ? sv[1 < B_FIXED ? 1 : 0].y : 0.0f;
        const float s1z = B_FIXED >= 2 ? sv[1 < B_FIXED ? 1 : 0].z : 0.0f;
        const float s1w = B_FIXED >= 2 ? sv[1 < B_FIXED ? 1 : 0].w : 0.0f;
        const float s2x = B_FIXED >= 3 ? sv[2 < B_FIXED ? 2 : 0].x : 0.0f;
        const float s2y = B_FIXED >= 3 ? sv[2 < B_FIXED ? 2 : 0].y : 0.0f;
        const float s2z = B_FIXED >= 3 ? sv[2 < B_FIXED ? 2 : 0].z : 0.0f;
        const float s2w = B_FIXED >= 3 ? sv[2 < B_FIXED ? 2 : 0].w : 0.0f;
        const float s3x = B_FIXED >= 4 ? sv[3 < B_FIXED ? 3 : 0].x : 0.0f;
        const float s3y = B_FIXED >= 4 ? sv[3 < B_FIXED ? 3 : 0].y : 0.0f;
        const float s3z = B_FIXED >= 4 ? sv[3 < B_FIXED ? 3 : 0].z : 0.0f;
        const float s3w = B_FIXED >= 4 ? sv[3 < B_FIXED ? 3 : 0].w : 0.0f;

        dst4[0] = make_float4(depth_mix_eval_el<B_FIXED>(s_p[0], xv.x, s0x, s1x, s2x, s3x),
                              depth_mix_eval_el<B_FIXED>(s_p[1], xv.x, s0x, s1x, s2x, s3x),
                              depth_mix_eval_el<B_FIXED>(s_p[2], xv.x, s0x, s1x, s2x, s3x),
                              depth_mix_eval_el<B_FIXED>(s_p[3], xv.x, s0x, s1x, s2x, s3x));
        dst4[1] = make_float4(depth_mix_eval_el<B_FIXED>(s_p[0], xv.y, s0y, s1y, s2y, s3y),
                              depth_mix_eval_el<B_FIXED>(s_p[1], xv.y, s0y, s1y, s2y, s3y),
                              depth_mix_eval_el<B_FIXED>(s_p[2], xv.y, s0y, s1y, s2y, s3y),
                              depth_mix_eval_el<B_FIXED>(s_p[3], xv.y, s0y, s1y, s2y, s3y));
        dst4[2] = make_float4(depth_mix_eval_el<B_FIXED>(s_p[0], xv.z, s0z, s1z, s2z, s3z),
                              depth_mix_eval_el<B_FIXED>(s_p[1], xv.z, s0z, s1z, s2z, s3z),
                              depth_mix_eval_el<B_FIXED>(s_p[2], xv.z, s0z, s1z, s2z, s3z),
                              depth_mix_eval_el<B_FIXED>(s_p[3], xv.z, s0z, s1z, s2z, s3z));
        dst4[3] = make_float4(depth_mix_eval_el<B_FIXED>(s_p[0], xv.w, s0w, s1w, s2w, s3w),
                              depth_mix_eval_el<B_FIXED>(s_p[1], xv.w, s0w, s1w, s2w, s3w),
                              depth_mix_eval_el<B_FIXED>(s_p[2], xv.w, s0w, s1w, s2w, s3w),
                              depth_mix_eval_el<B_FIXED>(s_p[3], xv.w, s0w, s1w, s2w, s3w));
    } else {
        float4 o[Q_FIXED];
#pragma unroll
        for (int q = 0; q < Q_FIXED; ++q) {
            const float pc = s_p[q][B_FIXED];
            float4 acc = make_float4(pc * xv.x, pc * xv.y, pc * xv.z, pc * xv.w);
#pragma unroll
            for (int r = 0; r < B_FIXED; ++r) {
                const float pr = s_p[q][r];
                acc.x = __fmaf_rn(pr, sv[r].x, acc.x);
                acc.y = __fmaf_rn(pr, sv[r].y, acc.y);
                acc.z = __fmaf_rn(pr, sv[r].z, acc.z);
                acc.w = __fmaf_rn(pr, sv[r].w, acc.w);
            }
            o[q] = acc;
        }
        if constexpr (Q_FIXED == 1) {
            dst4[0] = o[0];
        } else if constexpr (Q_FIXED == 2) {
            dst4[0] = make_float4(o[0].x, o[1].x, o[0].y, o[1].y);
            dst4[1] = make_float4(o[0].z, o[1].z, o[0].w, o[1].w);
        } else if constexpr (Q_FIXED == 3) {
            dst4[0] = make_float4(o[0].x, o[1].x, o[2].x, o[0].y);
            dst4[1] = make_float4(o[1].y, o[2].y, o[0].z, o[1].z);
            dst4[2] = make_float4(o[2].z, o[0].w, o[1].w, o[2].w);
        }
    }
}

template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = inkling2_ldg((const float4 *) x);
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = inkling2_ldg(x);
    }
}

template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC], const int stride) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        if (stride == 1) {
            *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        x[j*stride] = v[j];
    }
}

// General fallback for B > 4 (up to 16), Q > 4, n > 2304, or unaligned pointers.
// Uses __ldg (48 KB L1 cache retains stack/cur between Pass 1 and Pass 2 on GP104),
// warp-0 softmax reduction, and branchless SFU expf/fdiv.
template <int block_size, int VEC>
static __global__ __launch_bounds__(block_size) void depth_mix_f32_general(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] = __fmaf_rn(si[j], qi[j], acc[r]);
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     = __fmaf_rn(xi[j], qi[j], acc[MAX]);
            acc[MAX + 1] = __fmaf_rn(xi[j], xi[j], acc[MAX + 1]);
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
    __shared__ float s_p[MAX + 1];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum<WARP_SIZE, true>(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < B || lane == MAX || (norm_cur && lane == MAX + 1)) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                s += s_acc[w][lane];
            }
            s_acc[0][lane] = s;
        }
        inkling2_syncwarp();

        if (lane == 0) {
            const float sc = norm_cur ? rsqrtf(s_acc[0][MAX + 1] / (float) n + eps) : 1.0f;
            float mx = scale * (sc * s_acc[0][MAX]);
            for (int r = 0; r < B; ++r) {
                const float v = scale * s_acc[0][r];
                s_p[r] = v;
                mx = fmaxf(mx, v);
            }
            const float p_cur = inkling2_expf(scale * (sc * s_acc[0][MAX]) - mx);
            float sum = p_cur;
            for (int r = 0; r < B; ++r) {
                const float e = inkling2_expf(s_p[r] - mx);
                s_p[r] = e;
                sum += e;
            }
            const float inv = inkling2_fdiv(1.0f, sum);
            for (int r = 0; r < B; ++r) {
                s_p[r] *= inv;
            }
            s_p[MAX] = p_cur * inv * sc;
        }
    }
    __syncthreads();

    const float p_cur = s_p[MAX];
    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                const float pr = s_p[r];
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] = __fmaf_rn(pr, si[j], o[j]);
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] = __fmaf_rn(p_cur, xi[j], o[j]);
        }

        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
    }
}

template <int BLOCK_SIZE, int B_FIXED, bool EXACT_N>
static void launch_depth_mix_reg_q(
        const ggml_cuda_kernel_launch_params & params, int Q,
        const float * stack, const float * cur, const float * query, float * dst,
        int n, int64_t stack_s1, int64_t stack_s2, int64_t cur_s1, int64_t query_s1,
        bool norm_cur, float eps, float scale) {
    switch (Q) {
        case 1: ggml_cuda_kernel_launch(depth_mix_f32_reg<BLOCK_SIZE, B_FIXED, 1, EXACT_N>, params, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 2: ggml_cuda_kernel_launch(depth_mix_f32_reg<BLOCK_SIZE, B_FIXED, 2, EXACT_N>, params, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 3: ggml_cuda_kernel_launch(depth_mix_f32_reg<BLOCK_SIZE, B_FIXED, 3, EXACT_N>, params, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 4: ggml_cuda_kernel_launch(depth_mix_f32_reg<BLOCK_SIZE, B_FIXED, 4, EXACT_N>, params, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
    }
}

template <int BLOCK_SIZE, bool EXACT_N>
static void launch_depth_mix_reg(
        const ggml_cuda_kernel_launch_params & params, int B, int Q,
        const float * stack, const float * cur, const float * query, float * dst,
        int n, int64_t stack_s1, int64_t stack_s2, int64_t cur_s1, int64_t query_s1,
        bool norm_cur, float eps, float scale) {
    switch (B) {
        case 1: launch_depth_mix_reg_q<BLOCK_SIZE, 1, EXACT_N>(params, Q, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 2: launch_depth_mix_reg_q<BLOCK_SIZE, 2, EXACT_N>(params, Q, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 3: launch_depth_mix_reg_q<BLOCK_SIZE, 3, EXACT_N>(params, Q, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
        case 4: launch_depth_mix_reg_q<BLOCK_SIZE, 4, EXACT_N>(params, Q, stack, cur, query, dst, n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); break;
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int64_t stack_s1 = stack->nb[1]/sizeof(float);
    const int64_t stack_s2 = stack->nb[2]/sizeof(float);
    const int64_t cur_s1   = cur->nb[2]/sizeof(float);
    const int64_t query_s1 = query->nb[1]/sizeof(float);

    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;

    if (use_vec4 && B <= 4 && Q <= 4 && n <= 2304) {
        if (n == 2304) {
            constexpr int BS = 576; // 18 warps on CUDA (exact fit: 576 * 4 == 2304)
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) T, 1, 1), dim3(BS, 1, 1), 0, ctx.stream());
            launch_depth_mix_reg<BS, true>(params, (int) B, (int) Q,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
            return;
        }
        if (n <= 1024) {
            constexpr int BS = 256;
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) T, 1, 1), dim3(BS, 1, 1), 0, ctx.stream());
            launch_depth_mix_reg<BS, false>(params, (int) B, (int) Q,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
            return;
        }
        constexpr int BS = 576;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) T, 1, 1), dim3(BS, 1, 1), 0, ctx.stream());
        launch_depth_mix_reg<BS, false>(params, (int) B, (int) Q,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                (int) n, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
        return;
    }

    const int  block_size = 192;
    const dim3 grid((unsigned) Q, (unsigned) T, 1);
    auto kernel = use_vec4 ? depth_mix_f32_general<block_size, 4> : depth_mix_f32_general<block_size, 1>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
}

// =============================================================================
// 4. LOOP CONTROLLER: gate = w_down . [rms_norm(cur); rms_norm(msg)],
//                     dst  = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
// Supports F32, F16, BF16, and Q8_0 weight matrices (2x-3.76x less VRAM & GDDR5X traffic
// vs F32, while computing in full-rate FP32 on GP104 with zero sm_61 HFMA2 penalty).
// =============================================================================

static __device__ __forceinline__ float inkling2_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(((uint32_t) raw) << 16);
}

// Load 4 adjacent weights at float4 index `iv` (element index `iv * 4`) from row byte pointer `row`.
// Streaming loads (*p) bypass GP104's 48 KB L1 cache because weights have zero cross-block reuse.
template <ggml_type WT>
static __device__ __forceinline__ float4 loop_ctrl_load_w4(const char * row, int iv) {
    if constexpr (WT == GGML_TYPE_F32) {
        return ((const float4 *) row)[iv];
    } else if constexpr (WT == GGML_TYPE_F16) {
        const uint2 raw = ((const uint2 *) row)[iv];
        const half2 h0  = *reinterpret_cast<const half2 *>(&raw.x);
        const half2 h1  = *reinterpret_cast<const half2 *>(&raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (WT == GGML_TYPE_BF16) {
        const uint2 raw = ((const uint2 *) row)[iv];
        return make_float4(
                __uint_as_float((raw.x & 0xFFFFu) << 16),
                __uint_as_float(raw.x & 0xFFFF0000u),
                __uint_as_float((raw.y & 0xFFFFu) << 16),
                __uint_as_float(raw.y & 0xFFFF0000u));
    } else if constexpr (WT == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = (const block_q8_0 *) row + (iv >> 3);
        const float d          = __half2float(*(const half *) &blk->d);
        const int8_t * q       = blk->qs + ((iv & 7) << 2);
        return make_float4(d * (float) q[0], d * (float) q[1], d * (float) q[2], d * (float) q[3]);
    } else {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <ggml_type WT>
static __device__ __forceinline__ float loop_ctrl_load_w1(const char * row, int i) {
    if constexpr (WT == GGML_TYPE_F32) {
        return ((const float *) row)[i];
    } else if constexpr (WT == GGML_TYPE_F16) {
        return __half2float(((const half *) row)[i]);
    } else if constexpr (WT == GGML_TYPE_BF16) {
        return inkling2_bf16_to_f32(((const uint16_t *) row)[i]);
    } else if constexpr (WT == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = (const block_q8_0 *) row + (i >> 5);
        return __half2float(*(const half *) &blk->d) * (float) blk->qs[i & 31];
    } else {
        return 0.0f;
    }
}

static size_t loop_ctrl_half_row_bytes(ggml_type t, int64_t n) {
    if (t == GGML_TYPE_F32)  return (size_t) n * sizeof(float);
    if (t == GGML_TYPE_F16)  return (size_t) n * 2;
    if (t == GGML_TYPE_BF16) return (size_t) n * 2;
    if (t == GGML_TYPE_Q8_0) return (size_t) (n / QK8_0) * sizeof(block_q8_0);
    return 0;
}

template <int T_FIXED, int T_CAP>
static __device__ __forceinline__ void loop_ctrl_down_accum_v4(
        const float * cur, const float * msg, int64_t cur_s1, int64_t msg_s1, int T, int iv,
        const float4 & w0, const float4 & w1,
        float (&ss_x)[T_CAP], float (&ss_y)[T_CAP], float (&dd_x)[T_CAP], float (&dd_y)[T_CAP]) {
#pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        if (T_FIXED > 0 || t < T) {
            const float4 c = inkling2_ldg((const float4 *) (cur + (int64_t) t * cur_s1) + iv);
            const float4 m = inkling2_ldg((const float4 *) (msg + (int64_t) t * msg_s1) + iv);

            ss_x[t] = __fmaf_rn(c.x, c.x, ss_x[t]);
            ss_x[t] = __fmaf_rn(c.y, c.y, ss_x[t]);
            ss_x[t] = __fmaf_rn(c.z, c.z, ss_x[t]);
            ss_x[t] = __fmaf_rn(c.w, c.w, ss_x[t]);

            ss_y[t] = __fmaf_rn(m.x, m.x, ss_y[t]);
            ss_y[t] = __fmaf_rn(m.y, m.y, ss_y[t]);
            ss_y[t] = __fmaf_rn(m.z, m.z, ss_y[t]);
            ss_y[t] = __fmaf_rn(m.w, m.w, ss_y[t]);

            dd_x[t] = __fmaf_rn(w0.x, c.x, dd_x[t]);
            dd_x[t] = __fmaf_rn(w0.y, c.y, dd_x[t]);
            dd_x[t] = __fmaf_rn(w0.z, c.z, dd_x[t]);
            dd_x[t] = __fmaf_rn(w0.w, c.w, dd_x[t]);

            dd_y[t] = __fmaf_rn(w1.x, m.x, dd_y[t]);
            dd_y[t] = __fmaf_rn(w1.y, m.y, dd_y[t]);
            dd_y[t] = __fmaf_rn(w1.z, m.z, dd_y[t]);
            dd_y[t] = __fmaf_rn(w1.w, m.w, dd_y[t]);
        }
    }
}

// Multi-token float4 down projection: one block per rank row processes ALL T tokens at once,
// reading w_down ONCE instead of T times (up to 5x-8x less DRAM traffic on speculative decode).
// - w_down uses streaming loads (*p, bypassing GP104's 48 KB L1) while cur + msg (18 KB) use
//   __ldg so they stay 100% pinned in L1 across all 64 rank blocks.
// - EXACT_N2304 statically unrolls all 3 iterations (BS=192, n4=576) and issues all 6 streaming
//   weight loads concurrently for T=1 to triple-buffer GP104 GDDR5/GDDR5X DRAM latency.
template <int BLOCK_SIZE, int T_FIXED, bool EXACT_N2304, ggml_type WT>
static __global__ __launch_bounds__(BLOCK_SIZE) void loop_ctrl_down_f32_v4(
        const float * cur, const float * msg, const char * w, float * gate,
        const int n, const int T_arg,
        const int64_t cur_s1, const int64_t msg_s1, const size_t w_nb1, const size_t w_half_bytes,
        const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    constexpr int NW    = BLOCK_SIZE / WARP_SIZE;
    constexpr int T_CAP = T_FIXED > 0 ? T_FIXED : GGML_CUDA_LOOP_CTRL_MAX_TOKENS;

    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int T    = T_FIXED > 0 ? T_FIXED : T_arg;
    const int n4   = EXACT_N2304 ? 576 : (n / 4);

    const char * wr0 = w + (size_t) r * w_nb1;
    const char * wr1 = wr0 + w_half_bytes;

    float ss_x[T_CAP];
    float ss_y[T_CAP];
    float dd_x[T_CAP];
    float dd_y[T_CAP];
#pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        ss_x[t] = 0.0f;
        ss_y[t] = 0.0f;
        dd_x[t] = 0.0f;
        dd_y[t] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    if constexpr (EXACT_N2304 && BLOCK_SIZE == 192) {
        if constexpr (T_FIXED == 1) {
            const float4 w0_0 = loop_ctrl_load_w4<WT>(wr0, tid);
            const float4 w1_0 = loop_ctrl_load_w4<WT>(wr1, tid);
            const float4 w0_1 = loop_ctrl_load_w4<WT>(wr0, tid + 192);
            const float4 w1_1 = loop_ctrl_load_w4<WT>(wr1, tid + 192);
            const float4 w0_2 = loop_ctrl_load_w4<WT>(wr0, tid + 384);
            const float4 w1_2 = loop_ctrl_load_w4<WT>(wr1, tid + 384);
            loop_ctrl_down_accum_v4<T_FIXED, T_CAP>(cur, msg, cur_s1, msg_s1, T, tid,       w0_0, w1_0, ss_x, ss_y, dd_x, dd_y);
            loop_ctrl_down_accum_v4<T_FIXED, T_CAP>(cur, msg, cur_s1, msg_s1, T, tid + 192, w0_1, w1_1, ss_x, ss_y, dd_x, dd_y);
            loop_ctrl_down_accum_v4<T_FIXED, T_CAP>(cur, msg, cur_s1, msg_s1, T, tid + 384, w0_2, w1_2, ss_x, ss_y, dd_x, dd_y);
        } else {
#pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int iv = tid + iter * 192;
                loop_ctrl_down_accum_v4<T_FIXED, T_CAP>(cur, msg, cur_s1, msg_s1, T, iv,
                        loop_ctrl_load_w4<WT>(wr0, iv), loop_ctrl_load_w4<WT>(wr1, iv), ss_x, ss_y, dd_x, dd_y);
            }
        }
    } else {
        for (int iv = tid; iv < n4; iv += BLOCK_SIZE) {
            loop_ctrl_down_accum_v4<T_FIXED, T_CAP>(cur, msg, cur_s1, msg_s1, T, iv,
                    loop_ctrl_load_w4<WT>(wr0, iv), loop_ctrl_load_w4<WT>(wr1, iv), ss_x, ss_y, dd_x, dd_y);
        }
    }

    __shared__ float s_red[NW][T_CAP * 4];
#pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        if (T_FIXED > 0 || t < T) {
            ss_x[t] = warp_reduce_sum<WARP_SIZE, true>(ss_x[t]);
            ss_y[t] = warp_reduce_sum<WARP_SIZE, true>(ss_y[t]);
            dd_x[t] = warp_reduce_sum<WARP_SIZE, true>(dd_x[t]);
            dd_y[t] = warp_reduce_sum<WARP_SIZE, true>(dd_y[t]);
            if (lane == 0) {
                s_red[warp][t * 4 + 0] = ss_x[t];
                s_red[warp][t * 4 + 1] = ss_y[t];
                s_red[warp][t * 4 + 2] = dd_x[t];
                s_red[warp][t * 4 + 3] = dd_y[t];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int n_cols = T * 4;
        if (lane < n_cols) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int w_idx = 0; w_idx + 1 < NW; w_idx += 2) {
                s0 += s_red[w_idx][lane];
                s1 += s_red[w_idx + 1][lane];
            }
            if constexpr (NW % 2 == 1) {
                s0 += s_red[NW - 1][lane];
            }
            s_red[0][lane] = s0 + s1;
        }
        inkling2_syncwarp();

        if (lane < T) {
            const float inv_n = 1.0f / (float) n;
            const float sx = s_red[0][lane * 4 + 0];
            const float sy = s_red[0][lane * 4 + 1];
            const float dx = s_red[0][lane * 4 + 2];
            const float dy = s_red[0][lane * 4 + 3];
            gate[(int64_t) lane * gate_s1 + r] = rsqrtf(sx * inv_n + eps) * dx + rsqrtf(sy * inv_n + eps) * dy;
        }
    }
}

// Scalar multi-token fallback for odd n or unaligned pointers.
template <int BLOCK_SIZE, ggml_type WT>
static __global__ __launch_bounds__(BLOCK_SIZE) void loop_ctrl_down_f32_scalar(
        const float * cur, const float * msg, const char * w, float * gate,
        const int n, const int T,
        const int64_t cur_s1, const int64_t msg_s1, const size_t w_nb1, const size_t w_half_bytes,
        const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    constexpr int NW    = BLOCK_SIZE / WARP_SIZE;
    constexpr int T_CAP = GGML_CUDA_LOOP_CTRL_MAX_TOKENS;

    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const char * wr0 = w + (size_t) r * w_nb1;
    const char * wr1 = wr0 + w_half_bytes;

    float ss_x[T_CAP], ss_y[T_CAP], dd_x[T_CAP], dd_y[T_CAP];
#pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        ss_x[t] = ss_y[t] = dd_x[t] = dd_y[t] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid; i < n; i += BLOCK_SIZE) {
        const float w0 = loop_ctrl_load_w1<WT>(wr0, i);
        const float w1 = loop_ctrl_load_w1<WT>(wr1, i);
        for (int t = 0; t < T; ++t) {
            const float c = inkling2_ldg(cur + (int64_t) t * cur_s1 + i);
            const float m = inkling2_ldg(msg + (int64_t) t * msg_s1 + i);
            ss_x[t] = __fmaf_rn(c, c, ss_x[t]);
            ss_y[t] = __fmaf_rn(m, m, ss_y[t]);
            dd_x[t] = __fmaf_rn(w0, c, dd_x[t]);
            dd_y[t] = __fmaf_rn(w1, m, dd_y[t]);
        }
    }

    __shared__ float s_red[NW][T_CAP * 4];
    for (int t = 0; t < T; ++t) {
        ss_x[t] = warp_reduce_sum<WARP_SIZE, true>(ss_x[t]);
        ss_y[t] = warp_reduce_sum<WARP_SIZE, true>(ss_y[t]);
        dd_x[t] = warp_reduce_sum<WARP_SIZE, true>(dd_x[t]);
        dd_y[t] = warp_reduce_sum<WARP_SIZE, true>(dd_y[t]);
        if (lane == 0) {
            s_red[warp][t * 4 + 0] = ss_x[t];
            s_red[warp][t * 4 + 1] = ss_y[t];
            s_red[warp][t * 4 + 2] = dd_x[t];
            s_red[warp][t * 4 + 3] = dd_y[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < T * 4) {
            float s = 0.0f;
#pragma unroll
            for (int w_idx = 0; w_idx < NW; ++w_idx) {
                s += s_red[w_idx][lane];
            }
            s_red[0][lane] = s;
        }
        inkling2_syncwarp();

        if (lane < T) {
            const float inv_n = 1.0f / (float) n;
            gate[(int64_t) lane * gate_s1 + r] =
                rsqrtf(s_red[0][lane * 4 + 0] * inv_n + eps) * s_red[0][lane * 4 + 2] +
                rsqrtf(s_red[0][lane * 4 + 1] * inv_n + eps) * s_red[0][lane * 4 + 3];
        }
    }
}

// Multi-token float4 up projection + combine (covers Inkling 2 Mini rank=64 and any rank%4==0):
// - 256 threads = 16 half-warps; each half-warp computes 2 output channels -> 32 channels/block
//   (72 blocks for n=2304 -> 3.6 blocks/SM on GP104).
// - For rank=64, both rows' wg and wf streaming loads are hoisted back-to-back while gate stays
//   in registers across both rows.
// - Final combine uses full 32-thread warps for 100% coalesced cur/msg loads, parallel tanh,
//   and 100% coalesced 128-byte dst stores.
template <int T_FIXED, bool RANK64, ggml_type WGT, ggml_type WFT>
static __global__ __launch_bounds__(256) void loop_ctrl_up_f32_v4(
        const float * cur, const float * msg, const float * gate,
        const char * wg, const char * wf, float * dst,
        const int n, const int rank, const int T_arg,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const size_t wg_nb1, const size_t wf_nb1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    constexpr int T_CAP = T_FIXED > 0 ? T_FIXED : GGML_CUDA_LOOP_CTRL_MAX_TOKENS;
    constexpr int ROWS  = 32; // 16 half-warps * 2 rows each

    const int tid      = threadIdx.x;
    const int hw       = tid >> 4; // 0..15
    const int sublane  = tid & 15; // 0..15
    const int row_base = blockIdx.x * ROWS;
    const int T        = T_FIXED > 0 ? T_FIXED : T_arg;
    const int rank4    = RANK64 ? 16 : (rank / 4);

    // Stage gate [T, rank] in shared memory for RANK64 (<= 2 KB); for larger ranks read via __ldg.
    __shared__ float4 s_gate[T_CAP][16];
    __shared__ float  s_g[T_CAP][ROWS];
    __shared__ float  s_f[T_CAP][ROWS];

    ggml_cuda_pdl_sync();

    if constexpr (RANK64) {
        const int total_g4 = T * 16;
        if (tid < total_g4) {
            const int t_idx = tid >> 4;
            const int k4    = tid & 15;
            s_gate[t_idx][k4] = inkling2_ldg((const float4 *) (gate + (int64_t) t_idx * gate_s1) + k4);
        }
        __syncthreads();
    }

    if constexpr (RANK64) {
        float4 gx[T_CAP];
#pragma unroll
        for (int t = 0; t < T_CAP; ++t) {
            if (T_FIXED > 0 || t < T) {
                gx[t] = s_gate[t][sublane];
            }
        }

        const int lr0 = hw * 2;
        const int lr1 = lr0 + 1;
        const int i0  = row_base + lr0;
        const int i1  = row_base + lr1;

        if (i0 < n) {
            const char * wgr0 = wg + (size_t) i0 * wg_nb1;
            const char * wfr0 = wf + (size_t) i0 * wf_nb1;
            const bool has1   = (i1 < n);
            const char * wgr1 = wg + (size_t) i1 * wg_nb1;
            const char * wfr1 = wf + (size_t) i1 * wf_nb1;

            // Hoist both rows' streaming weight loads concurrently (2x MLP per half-warp).
            const float4 wg0 = loop_ctrl_load_w4<WGT>(wgr0, sublane);
            const float4 wf0 = loop_ctrl_load_w4<WFT>(wfr0, sublane);
            const float4 wg1 = has1 ? loop_ctrl_load_w4<WGT>(wgr1, sublane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 wf1 = has1 ? loop_ctrl_load_w4<WFT>(wfr1, sublane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
            for (int t = 0; t < T_CAP; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const float4 xt = gx[t];
                    float g0 = __fmaf_rn(wg0.w, xt.w, __fmaf_rn(wg0.z, xt.z, __fmaf_rn(wg0.y, xt.y, wg0.x * xt.x)));
                    float f0 = __fmaf_rn(wf0.w, xt.w, __fmaf_rn(wf0.z, xt.z, __fmaf_rn(wf0.y, xt.y, wf0.x * xt.x)));
                    g0 = warp_reduce_sum<16, true>(g0);
                    f0 = warp_reduce_sum<16, true>(f0);
                    if (sublane == 0) {
                        s_g[t][lr0] = g0;
                        s_f[t][lr0] = f0;
                    }
                    if (has1) {
                        float g1 = __fmaf_rn(wg1.w, xt.w, __fmaf_rn(wg1.z, xt.z, __fmaf_rn(wg1.y, xt.y, wg1.x * xt.x)));
                        float f1 = __fmaf_rn(wf1.w, xt.w, __fmaf_rn(wf1.z, xt.z, __fmaf_rn(wf1.y, xt.y, wf1.x * xt.x)));
                        g1 = warp_reduce_sum<16, true>(g1);
                        f1 = warp_reduce_sum<16, true>(f1);
                        if (sublane == 0) {
                            s_g[t][lr1] = g1;
                            s_f[t][lr1] = f1;
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int local_r = hw * 2 + ri;
            const int i       = row_base + local_r;
            if (i < n) {
                float g[T_CAP];
                float f[T_CAP];
#pragma unroll
                for (int t = 0; t < T_CAP; ++t) {
                    g[t] = 0.0f;
                    f[t] = 0.0f;
                }
                const char * wgr = wg + (size_t) i * wg_nb1;
                const char * wfr = wf + (size_t) i * wf_nb1;
                for (int k4 = sublane; k4 < rank4; k4 += 16) {
                    const float4 wg4 = loop_ctrl_load_w4<WGT>(wgr, k4);
                    const float4 wf4 = loop_ctrl_load_w4<WFT>(wfr, k4);
#pragma unroll
                    for (int t = 0; t < T_CAP; ++t) {
                        if (T_FIXED > 0 || t < T) {
                            const float4 gx = inkling2_ldg((const float4 *) (gate + (int64_t) t * gate_s1) + k4);
                            g[t] = __fmaf_rn(wg4.x, gx.x, g[t]);
                            g[t] = __fmaf_rn(wg4.y, gx.y, g[t]);
                            g[t] = __fmaf_rn(wg4.z, gx.z, g[t]);
                            g[t] = __fmaf_rn(wg4.w, gx.w, g[t]);

                            f[t] = __fmaf_rn(wf4.x, gx.x, f[t]);
                            f[t] = __fmaf_rn(wf4.y, gx.y, f[t]);
                            f[t] = __fmaf_rn(wf4.z, gx.z, f[t]);
                            f[t] = __fmaf_rn(wf4.w, gx.w, f[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < T_CAP; ++t) {
                    if (T_FIXED > 0 || t < T) {
                        g[t] = warp_reduce_sum<16, true>(g[t]);
                        f[t] = warp_reduce_sum<16, true>(f[t]);
                        if (sublane == 0) {
                            s_g[t][local_r] = g[t];
                            s_f[t][local_r] = f[t];
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    // Full-warp coalesced combine & store: warp t handles token t across all 32 adjacent channels.
    const int t_idx = tid >> 5;
    const int lane  = tid & 31;
    if (t_idx < T) {
        const int i = row_base + lane;
        if (i < n) {
            const float c = cur[(int64_t) t_idx * cur_s1 + i];
            const float m = msg[(int64_t) t_idx * msg_s1 + i];
            const float f = s_f[t_idx][lane];
            const float g = s_g[t_idx][lane];
            const float a = __fsub_rn(c, __fmul_rn(inkling2_tanhf(f), c));
            dst[(int64_t) t_idx * dst_s1 + i] = __fadd_rn(a, __fmul_rn(inkling2_tanhf(g), m));
        }
    }
}

// Scalar multi-token fallback for unaligned, non-multiple-of-4 rank, or mixed weight types.
template <ggml_type WGT, ggml_type WFT>
static __global__ __launch_bounds__(256) void loop_ctrl_up_f32_scalar(
        const float * cur, const float * msg, const float * gate,
        const char * wg, const char * wf, float * dst,
        const int n, const int rank, const int T,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const size_t wg_nb1, const size_t wf_nb1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    constexpr int T_CAP = GGML_CUDA_LOOP_CTRL_MAX_TOKENS;
    const int i    = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    float g[T_CAP];
    float f[T_CAP];
#pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        g[t] = 0.0f;
        f[t] = 0.0f;
    }

    const char * wgr = wg + (size_t) i * wg_nb1;
    const char * wfr = wf + (size_t) i * wf_nb1;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float wgv = loop_ctrl_load_w1<WGT>(wgr, k);
        const float wfv = loop_ctrl_load_w1<WFT>(wfr, k);
        for (int t = 0; t < T; ++t) {
            const float x = inkling2_ldg(gate + (int64_t) t * gate_s1 + k);
            g[t] = __fmaf_rn(wgv, x, g[t]);
            f[t] = __fmaf_rn(wfv, x, f[t]);
        }
    }

    for (int t = 0; t < T; ++t) {
        g[t] = warp_reduce_sum<WARP_SIZE, true>(g[t]);
        f[t] = warp_reduce_sum<WARP_SIZE, true>(f[t]);
        if (lane == 0) {
            const float c = cur[(int64_t) t * cur_s1 + i];
            const float m = msg[(int64_t) t * msg_s1 + i];
            const float a = __fsub_rn(c, __fmul_rn(inkling2_tanhf(f[t]), c));
            dst[(int64_t) t * dst_s1 + i] = __fadd_rn(a, __fmul_rn(inkling2_tanhf(g[t]), m));
        }
    }
}

template <int BLOCK_SIZE, bool EXACT_N2304, ggml_type WT>
static void launch_loop_ctrl_down_v4_t(
        const ggml_cuda_kernel_launch_params & params, int T,
        const float * cur, const float * msg, const char * w, float * gate,
        int n, int64_t cur_s1, int64_t msg_s1, size_t w_nb1, size_t w_half_bytes, int64_t gate_s1, float eps) {
    switch (T) {
        case 1: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 1, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
        case 2: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 2, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
        case 3: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 3, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
        case 4: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 4, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
        case 5: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 5, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
        default: ggml_cuda_kernel_launch(loop_ctrl_down_f32_v4<BLOCK_SIZE, 0, EXACT_N2304, WT>, params, cur, msg, w, gate, n, T, cur_s1, msg_s1, w_nb1, w_half_bytes, gate_s1, eps); break;
    }
}

template <ggml_type WT>
static void dispatch_loop_ctrl_down(
        cudaStream_t stream, const ggml_tensor * cur, const ggml_tensor * msg, const ggml_tensor * w_down,
        ggml_tensor * gate, float eps) {
    const int64_t n       = cur->ne[0];
    const int64_t T       = cur->ne[1];
    const int64_t rank    = w_down->ne[1];
    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const size_t  wd_nb1  = w_down->nb[1];
    const size_t  w_half  = loop_ctrl_half_row_bytes(WT, n);

    const size_t w_align = (WT == GGML_TYPE_F32) ? 16 : (WT == GGML_TYPE_Q8_0) ? 2 : 8;
    const bool w_ok = (WT == GGML_TYPE_Q8_0)
        ? (n % QK8_0 == 0 && (uintptr_t) w_down->data % 2 == 0)
        : (wd_nb1 % w_align == 0 && w_half % w_align == 0 && (uintptr_t) w_down->data % w_align == 0);
    const bool down_v4 =
        (n % 4 == 0) && w_ok &&
        (cur->nb[1] % 16 == 0) && (msg->nb[1] % 16 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data) % 16 == 0);

    if (down_v4) {
        if (n == 2304) {
            constexpr int BS = 192; // exact 3 unrolled iterations (576 float4s / 192)
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) rank, 1, 1), dim3(BS, 1, 1), 0, stream);
            launch_loop_ctrl_down_v4_t<BS, true, WT>(params, (int) T,
                    (const float *) cur->data, (const float *) msg->data, (const char *) w_down->data, (float *) gate->data,
                    (int) n, cur_s1, msg_s1, wd_nb1, w_half, gate_s1, eps);
        } else if (n % 768 == 0) {
            constexpr int BS = 192;
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) rank, 1, 1), dim3(BS, 1, 1), 0, stream);
            launch_loop_ctrl_down_v4_t<BS, false, WT>(params, (int) T,
                    (const float *) cur->data, (const float *) msg->data, (const char *) w_down->data, (float *) gate->data,
                    (int) n, cur_s1, msg_s1, wd_nb1, w_half, gate_s1, eps);
        } else {
            constexpr int BS = 256;
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) rank, 1, 1), dim3(BS, 1, 1), 0, stream);
            launch_loop_ctrl_down_v4_t<BS, false, WT>(params, (int) T,
                    (const float *) cur->data, (const float *) msg->data, (const char *) w_down->data, (float *) gate->data,
                    (int) n, cur_s1, msg_s1, wd_nb1, w_half, gate_s1, eps);
        }
    } else {
        constexpr int BS = 256;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) rank, 1, 1), dim3(BS, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32_scalar<BS, WT>, params,
                (const float *) cur->data, (const float *) msg->data, (const char *) w_down->data, (float *) gate->data,
                (int) n, (int) T, cur_s1, msg_s1, wd_nb1, w_half, gate_s1, eps);
    }
}

template <bool RANK64, ggml_type WGT, ggml_type WFT>
static void launch_loop_ctrl_up_v4_t(
        const ggml_cuda_kernel_launch_params & params, int T,
        const float * cur, const float * msg, const float * gate,
        const char * wg, const char * wf, float * dst,
        int n, int rank, int64_t cur_s1, int64_t msg_s1, int64_t gate_s1,
        size_t wg_nb1, size_t wf_nb1, int64_t dst_s1) {
    switch (T) {
        case 1: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<1, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
        case 2: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<2, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
        case 3: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<3, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
        case 4: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<4, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
        case 5: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<5, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
        default: ggml_cuda_kernel_launch(loop_ctrl_up_f32_v4<0, RANK64, WGT, WFT>, params, cur, msg, gate, wg, wf, dst, n, rank, T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1); break;
    }
}

template <ggml_type WGT, ggml_type WFT>
static void dispatch_loop_ctrl_up(
        cudaStream_t stream, const ggml_tensor * cur, const ggml_tensor * msg, const ggml_tensor * gate,
        const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * dst) {
    const int64_t n       = cur->ne[0];
    const int64_t T       = cur->ne[1];
    const int64_t rank    = w_gain->ne[0];
    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);
    const size_t  wg_nb1  = w_gain->nb[1];
    const size_t  wf_nb1  = w_forget->nb[1];

    const size_t wg_align = (WGT == GGML_TYPE_F32) ? 16 : (WGT == GGML_TYPE_Q8_0) ? 2 : 8;
    const size_t wf_align = (WFT == GGML_TYPE_F32) ? 16 : (WFT == GGML_TYPE_Q8_0) ? 2 : 8;
    const bool wg_ok = (WGT == GGML_TYPE_Q8_0)
        ? (rank % QK8_0 == 0 && (uintptr_t) w_gain->data % 2 == 0)
        : (wg_nb1 % wg_align == 0 && (uintptr_t) w_gain->data % wg_align == 0);
    const bool wf_ok = (WFT == GGML_TYPE_Q8_0)
        ? (rank % QK8_0 == 0 && (uintptr_t) w_forget->data % 2 == 0)
        : (wf_nb1 % wf_align == 0 && (uintptr_t) w_forget->data % wf_align == 0);
    const bool up_v4 =
        (rank % 4 == 0) && wg_ok && wf_ok &&
        (gate->nb[1] % 16 == 0) && ((uintptr_t) gate->data % 16 == 0);

    if (up_v4) {
        constexpr int ROWS_PER_BLOCK = 32;
        const ggml_cuda_kernel_launch_params params(
                dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 1, 1), dim3(256, 1, 1), 0, stream);
        if (rank == 64) {
            launch_loop_ctrl_up_v4_t<true, WGT, WFT>(params, (int) T,
                    (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                    (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data,
                    (int) n, (int) rank, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1);
        } else {
            launch_loop_ctrl_up_v4_t<false, WGT, WFT>(params, (int) T,
                    (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                    (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data,
                    (int) n, (int) rank, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1);
        }
    } else {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(
                dim3((unsigned) ((n + rows_per_block - 1) / rows_per_block), 1, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32_scalar<WGT, WFT>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data,
                (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, wg_nb1, wf_nb1, dst_s1);
    }
}

template <ggml_type WGT>
static void dispatch_loop_ctrl_up_mixed(
        cudaStream_t stream, const ggml_tensor * cur, const ggml_tensor * msg, const ggml_tensor * gate,
        const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * dst) {
    const int64_t n       = cur->ne[0];
    const int64_t T       = cur->ne[1];
    const int64_t rank    = w_gain->ne[0];
    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);
    const int rows_per_block = 8;
    const ggml_cuda_kernel_launch_params params(
            dim3((unsigned) ((n + rows_per_block - 1) / rows_per_block), 1, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
    switch (w_forget->type) {
        case GGML_TYPE_F32:  ggml_cuda_kernel_launch(loop_ctrl_up_f32_scalar<WGT, GGML_TYPE_F32 >, params, (const float *) cur->data, (const float *) msg->data, (const float *) gate->data, (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data, (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, w_gain->nb[1], w_forget->nb[1], dst_s1); break;
        case GGML_TYPE_F16:  ggml_cuda_kernel_launch(loop_ctrl_up_f32_scalar<WGT, GGML_TYPE_F16 >, params, (const float *) cur->data, (const float *) msg->data, (const float *) gate->data, (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data, (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, w_gain->nb[1], w_forget->nb[1], dst_s1); break;
        case GGML_TYPE_BF16: ggml_cuda_kernel_launch(loop_ctrl_up_f32_scalar<WGT, GGML_TYPE_BF16>, params, (const float *) cur->data, (const float *) msg->data, (const float *) gate->data, (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data, (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, w_gain->nb[1], w_forget->nb[1], dst_s1); break;
        case GGML_TYPE_Q8_0: ggml_cuda_kernel_launch(loop_ctrl_up_f32_scalar<WGT, GGML_TYPE_Q8_0>, params, (const float *) cur->data, (const float *) msg->data, (const float *) gate->data, (const char *) w_gain->data, (const char *) w_forget->data, (float *) dst->data, (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, w_gain->nb[1], w_forget->nb[1], dst_s1); break;
        default: GGML_ABORT("ggml_cuda_op_loop_ctrl: unsupported w_forget type");
    }
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32_strided(
        const float * cur, const float * msg, const float * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    // the token 0 block prefetches the constant row into L2 while the previous kernel runs, one prefetch per 32 byte sector
    if (t == 0) {
        for (int k = tid*8; k < 2*n; k += block_size*8) {
            ggml_cuda_prefetch_l2(wr + k);
        }
    }

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i*cur_s0];
        const float m = xm[i*msg_s0];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32_strided(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    // the token 0 warps prefetch the constant weight rows into L2 while the down kernel runs, one prefetch per 32 byte sector
    if (t == 0 && i < n) {
        for (int k = lane*8; k < rank; k += WARP_SIZE*8) {
            ggml_cuda_prefetch_l2(wg + i*wg_s1 + k);
            ggml_cuda_prefetch_l2(wf + i*wf_s1 + k);
        }
    }

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;
    const float   c  = cur[t*cur_s1 + i*cur_s0];
    const float   m  = msg[t*msg_s1 + i*msg_s0];

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = inkling2_ldg(gt + k);
        g = __fmaf_rn(inkling2_ldg(wg + i*wg_s1 + k), x, g);
        f = __fmaf_rn(inkling2_ldg(wf + i*wf_s1 + k), x, f);
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float a = __fsub_rn(c, __fmul_rn(inkling2_tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(inkling2_tanhf(g), m));
    }
}

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = dst->ne[0];
    const int64_t T    = dst->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    int64_t cur_s0, cur_s1, msg_s0, msg_s1;
    loop_ctrl_strides(cur, n, T, cur_s0, cur_s1);
    loop_ctrl_strides(msg, n, T, msg_s0, msg_s1);

    cudaStream_t stream = ctx.stream();

    if (cur->ne[0] != n || msg->ne[0] != n || cur_s0 != 1 || msg_s0 != 1) {
        GGML_ASSERT(w_down->type == GGML_TYPE_F32 && w_gain->type == GGML_TYPE_F32 && w_forget->type == GGML_TYPE_F32);
        {
            const int block_size = 256;
            const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(loop_ctrl_down_f32_strided<block_size>, params,
                    (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                    cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
        }
        {
            const int rows_per_block = 8;
            const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_strided, params,
                    (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                    (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                    cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (gate->nb[1]/sizeof(float)),
                    (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
        }
        return;
    }

    switch (w_down->type) {
        case GGML_TYPE_F32:  dispatch_loop_ctrl_down<GGML_TYPE_F32 >(stream, cur, msg, w_down, gate, eps); break;
        case GGML_TYPE_F16:  dispatch_loop_ctrl_down<GGML_TYPE_F16 >(stream, cur, msg, w_down, gate, eps); break;
        case GGML_TYPE_BF16: dispatch_loop_ctrl_down<GGML_TYPE_BF16>(stream, cur, msg, w_down, gate, eps); break;
        case GGML_TYPE_Q8_0: dispatch_loop_ctrl_down<GGML_TYPE_Q8_0>(stream, cur, msg, w_down, gate, eps); break;
        default: GGML_ABORT("ggml_cuda_op_loop_ctrl: unsupported w_down type");
    }

    if (w_gain->type == w_forget->type) {
        switch (w_gain->type) {
            case GGML_TYPE_F32:  dispatch_loop_ctrl_up<GGML_TYPE_F32,  GGML_TYPE_F32 >(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_F16:  dispatch_loop_ctrl_up<GGML_TYPE_F16,  GGML_TYPE_F16 >(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_BF16: dispatch_loop_ctrl_up<GGML_TYPE_BF16, GGML_TYPE_BF16>(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_Q8_0: dispatch_loop_ctrl_up<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            default: GGML_ABORT("ggml_cuda_op_loop_ctrl: unsupported w_gain/w_forget type");
        }
    } else {
        switch (w_gain->type) {
            case GGML_TYPE_F32:  dispatch_loop_ctrl_up_mixed<GGML_TYPE_F32 >(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_F16:  dispatch_loop_ctrl_up_mixed<GGML_TYPE_F16 >(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_BF16: dispatch_loop_ctrl_up_mixed<GGML_TYPE_BF16>(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            case GGML_TYPE_Q8_0: dispatch_loop_ctrl_up_mixed<GGML_TYPE_Q8_0>(stream, cur, msg, gate, w_gain, w_forget, dst); break;
            default: GGML_ABORT("ggml_cuda_op_loop_ctrl: unsupported w_gain type");
        }
    }
}

// one thread per bias row j, keeping its K <= GGML_CUDA_REL_BIAS_MAX_K weights in registers; a block takes the columns in tiles of REL_BIAS_COLS
// the dot product is full FP32 in k order, while the unfused MUL_MAT may use TF32 in cuBLAS, so the result is not bit-identical
static constexpr int REL_BIAS_COLS = 8;

static __global__ void rel_bias_f32(const float * w, const float * r, const float * s, float * dst,
        const int K, const int nrows_w, const int nrows, const int64_t ncols) {
    __shared__ float r_tile[REL_BIAS_COLS][GGML_CUDA_REL_BIAS_MAX_K];
    __shared__ float s_tile[REL_BIAS_COLS];

    ggml_cuda_pdl_lc();
    const int j = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    for (int64_t c0 = (int64_t) blockIdx.y*REL_BIAS_COLS; c0 < ncols; c0 += (int64_t) gridDim.y*REL_BIAS_COLS) {
        const int nc = (int) min((int64_t) REL_BIAS_COLS, ncols - c0);

        __syncthreads();
        for (int t = threadIdx.x; t < nc*K; t += blockDim.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            s_tile[t] = s[c0 + t];
        }
        __syncthreads();

        if (j >= nrows) {
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
                if (k < K) {
                    acc += wj[k]*r_tile[c][k];
                }
            }
            dst[(c0 + c)*nrows + j] = acc - s_tile[c];
        }
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(s) && ggml_is_contiguous(dst));

    const int     K     = (int) w->ne[0];
    const int     nrows = (int) dst->ne[0];
    const int64_t ncols = ggml_nrows(dst);
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && ggml_nelements(s) == ncols);

    const int  block_size = 64;
    // grid.y at most the SM count, so with more column tiles than SMs a block reuses the weights in its registers across tiles
    const int  nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    const dim3 grid((nrows + block_size - 1)/block_size, (unsigned) std::min<int64_t>((ncols + REL_BIAS_COLS - 1)/REL_BIAS_COLS, nsm), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(rel_bias_f32, params,
            (const float *) w->data, (const float *) r->data, (const float *) s->data, (float *) dst->data, K, (int) w->ne[1], nrows, ncols);
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        const bool ok_q = (n_pre == 0) && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q8_0);
        if (w->type != GGML_TYPE_F32 && !ok_q) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
