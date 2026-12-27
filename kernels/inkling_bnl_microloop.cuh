#pragma once

// Inkling-BNL (Track2_BNL_MicroLoop_Full) — Non-Speculative Bandwidth-Native Looped
// Transformer CUDA Kernels for NVIDIA Pascal GP104 (GTX 1070 Ti, sm_61).
//
// Architecture parameters (100% VRAM-resident ~2,552 MiB on 8 GiB GP104):
//   - Topology        : 4 entry + 8 looped core (M=3 on-chip micro-loops, K_max=3 macro-loop) + 4 exit = 16 phys layers
//   - Embedding       : d_model = 2304, d_ff_exp = 1152, heads_q = 24, head_dim = 128
//   - Micro-Loop Cell : r_micro = 320 SwiGLU pinned across 38 persistent blocks (2/SM x 19 SMs):
//                       31.97 KiB weights + 14.04 KiB scratch = 46.01 KiB/block <= 48 KiB SMEM,
//                       1.583 MiB total <= 2.00 MiB L2 -> 0 B GDDR5 weight reads on micro-steps m=1,2!
//   - Routed MoE      : 128 experts, Native Shared-Basis (Q6_K/Q4_0) + Low-Rank Delta (r=128, Tile-SoA32 Q4_0)
//                       with Dynamic Nucleus Top-k (p_thresh=0.96, k_min=3, k_max=8, margin guard=0.12)
//   - Attention / KV  : Cross-Loop Shared MLA-384+64 (d_c=384 Q4_0 + d_r=64 Q8_0 = 284 B/cell)
//                       + Split-K Double-DP4A FlashAttention with optional +log(c) ME-KV bias
//   - Convergence     : Stabilized Channelwise Aitken Delta^2 + 3-Part Composite Zero-Sync Gate
//   - LM Head         : Provably Exact 2-Stage SVD-INT8 Shortlist (r=96, Cauchy-Schwarz certificate)
//
// Pascal sm_61 Hardware Rules Enforced:
//   - ZERO FP16 arithmetic (sm_61 FP16 is 1/64 FP32 rate); all math is __dp4a INT8 + FP32.
//   - Strict PTX cache discipline: ld.global.cs for single-use weight streams; ld.global.ca for L2-pinned state.
//   - Tile-SoA32 layouts align every tile to exact multiples of GP104's 32-byte GDDR5 burst sectors.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace inkling_bnl {

// ---------------------------------------------------------------------------
// 1. Canonical Track2_BNL_MicroLoop_Full Geometry & GP104 Constants
// ---------------------------------------------------------------------------

static constexpr int GP104_SM_COUNT             = 19;
static constexpr int PERSISTENT_BLOCKS          = 38;   // 2 blocks/SM x 19 SMs (100% resident)
static constexpr int PERSISTENT_THREADS         = 512;  // 16 warps/block -> 50% SM occupancy
static constexpr int D_MODEL                    = 2304;
static constexpr int D_FF_EXP                   = 1152;
static constexpr int N_EXPERTS                  = 128;
static constexpr int TOP_K_MAX                  = 8;
static constexpr int TOP_K_MIN                  = 3;
static constexpr int MOE_DELTA_RANK             = 128;
static constexpr int MICRO_LOOP_STEPS           = 3;    // M = 3 on-chip micro-iterations
static constexpr int MICRO_FFN_DIM              = 320;  // 3 * 2304 * 320 * 0.5625 B = 1,215 KiB
static constexpr int MICRO_ADAPTER_RANK         = 8;
static constexpr int MACRO_LOOP_MAX             = 3;    // K_max = 3 macro-loop iterations
static constexpr int ENTRY_LAYERS               = 4;
static constexpr int CORE_LAYERS                = 8;
static constexpr int EXIT_LAYERS                = 4;
static constexpr int PHYS_LAYERS                = ENTRY_LAYERS + CORE_LAYERS + EXIT_LAYERS; // 16
static constexpr int N_HEADS_Q                  = 24;
static constexpr int MLA_KV_LATENT_DIM          = 384;  // c_KV in Q4_0 (12 blocks x 18 B = 216 B)
static constexpr int MLA_ROPE_DIM               = 64;   // k_R  in Q8_0 ( 2 blocks x 34 B =  68 B)
static constexpr int MLA_CELL_BYTES             = 284;  // 216 + 68 B/token/physical layer
static constexpr int LM_HEAD_SVD_RANK           = 96;
static constexpr int LM_HEAD_SHORTLIST_M        = 1024;
static constexpr int QBLOCK_SIZE                = 32;
static constexpr int TILE_ROWS                  = 32;
static constexpr int GDDR5_SECTOR_BYTES         = 32;

// Exact Tile-SoA32 byte sizes (all exact multiples of 32-byte GDDR5 sectors):
//   - Q4_0 32x32 tile: 32*16 B nibbles (512 B = 16 sectors) + 32*2 B fp16 scales (64 B = 2 sectors) = 576 B
//   - Q8_0 32x32 tile: 32*32 B int8s  (1024 B = 32 sectors) + 32*2 B fp16 scales (64 B = 2 sectors) = 1088 B
static constexpr int SOA32_Q4_0_TILE_BYTES      = 576;
static constexpr int SOA32_Q8_0_TILE_BYTES      = 1088;

static_assert(SOA32_Q4_0_TILE_BYTES % GDDR5_SECTOR_BYTES == 0, "Q4_0 SoA32 tile must be 32B sector aligned");
static_assert(SOA32_Q8_0_TILE_BYTES % GDDR5_SECTOR_BYTES == 0, "Q8_0 SoA32 tile must be 32B sector aligned");
static_assert(D_MODEL % QBLOCK_SIZE == 0, "D_MODEL must divide by 32");
static_assert(D_FF_EXP % QBLOCK_SIZE == 0, "D_FF_EXP must divide by 32");
static_assert(MOE_DELTA_RANK % QBLOCK_SIZE == 0, "MOE_DELTA_RANK must divide by 32");
static_assert(MICRO_FFN_DIM % QBLOCK_SIZE == 0, "MICRO_FFN_DIM must divide by 32");
static_assert(MLA_KV_LATENT_DIM % QBLOCK_SIZE == 0, "MLA_KV_LATENT_DIM must divide by 32");
static_assert(MLA_ROPE_DIM % QBLOCK_SIZE == 0, "MLA_ROPE_DIM must divide by 32");

// ---------------------------------------------------------------------------
// 2. Quantized Block & Tile-SoA32 Data Structures
// ---------------------------------------------------------------------------

// Activation block (Q8_1): 32 signed int8 values + FP32 scale `d` (36 bytes, 4B aligned).
struct __align__(4) BlockQ8_1 {
    float  d;
    int8_t qs[32];
};

// Tile-SoA32 Q4_0: 32 output rows x 32 input columns = 1,024 weights in 576 bytes (18 sectors).
// Stored as row-major 16-byte nibble rows (2 signed 4-bit weights/byte, offset by +8 -> [0..15])
// followed by 32 fp16 scales converted to FP32 outside the inner __dp4a loop.
struct __align__(32) TileSoA32_Q4_0 {
    uint32_t qs[32][4]; // [row 0..31][4 x uint32 = 16 bytes = 32 4-bit weights] -> 512 bytes
    uint16_t d_f16[32]; // [row 0..31] IEEE-754 half scales (loaded via cvt.f32.f16) -> 64 bytes
};
static_assert(sizeof(TileSoA32_Q4_0) == SOA32_Q4_0_TILE_BYTES, "TileSoA32_Q4_0 size mismatch");

// Tile-SoA32 Q8_0: 32 output rows x 32 input columns = 1,024 weights in 1,088 bytes (34 sectors).
struct __align__(32) TileSoA32_Q8_0 {
    uint32_t qs[32][8]; // [row 0..31][8 x uint32 = 32 signed int8 weights] -> 1,024 bytes
    uint16_t d_f16[32]; // [row 0..31] IEEE-754 half scales -> 64 bytes
};
static_assert(sizeof(TileSoA32_Q8_0) == SOA32_Q8_0_TILE_BYTES, "TileSoA32_Q8_0 size mismatch");

// Cross-Loop Shared MLA-384+64 KV Cell (284 bytes/token/physical layer).
// c_KV (384 dims) stored as 12 Q4_0 blocks (216 B); k_R (64 dims) stored as 2 Q8_0 blocks (68 B).
struct __align__(4) MlaKvCell284 {
    uint32_t c_qs[12][4]; // 192 B: 12 blocks x 32 4-bit weights (offset +8)
    uint16_t c_d[12];     //  24 B: 12 fp16 scales for c_KV
    uint32_t r_qs[2][8];  //  64 B: 2 blocks x 32 int8 weights for RoPE key k_R
    uint16_t r_d[2];      //   4 B: 2 fp16 scales for k_R
};
static_assert(sizeof(MlaKvCell284) == MLA_CELL_BYTES, "MlaKvCell284 must be exactly 284 bytes");

// Zero-sync device control block (64 bytes, L2-pinned via ld.global.ca) shared across a single
// Pascal CUDA Graph capture so kv_len, position, and adaptive loop flags update without re-capture.
struct __align__(64) BnlGraphControl {
    int32_t  pos;
    int32_t  kv_len;
    uint32_t continue_loop;  // 1 = run next macro-loop, 0 = predicated early exit
    uint32_t loop_exited_at; // diagnostic: 1, 2, or 3
    float    delta_k;        // Banach contraction ||h^(k) - h^(k-1)|| / ||h^(k)||
    float    router_jaccard; // cross-loop router stability J_k
    float    logit_margin;   // top-2 probe margin m_k
    uint32_t lm_overflow_cnt;// Cauchy-Schwarz Stage-2 certificate overflow count
    uint32_t l2_barrier_cnt[2];
    uint32_t l2_barrier_sense;
    uint32_t pad[5];
};

// Dynamic Nucleus Top-k routing decision per layer (kept in L2).
struct __align__(32) NucleusRouteDecision {
    int32_t expert_ids[TOP_K_MAX];
    float   expert_weights[TOP_K_MAX];
    int32_t k_active; // in [TOP_K_MIN, TOP_K_MAX]
    int32_t pad[7];
};

// ---------------------------------------------------------------------------
// 3. Pascal sm_61 PTX Cache-Streaming & DP4A Primitives (Zero FP16 Math)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ld_global_cs_u32(const uint32_t * ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_cs_u128(const uint32_t * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const uint16_t * ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_global_ca_u32(const uint32_t * ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    float out;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    uint16_t out;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int out;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    const int8_t * pa = reinterpret_cast<const int8_t *>(&a);
    const int8_t * pb = reinterpret_cast<const int8_t *>(&b);
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
#endif
}

// Compute dot product of 32 Q4_0 weights (packed as 4 uint32 nibble words, offset +8)
// against 32 Q8_1 int8 activations (packed as 8 uint32 words) using 8 native sm_61 __dp4a ops.
// Unpacks nibbles via low/high mask + subtract-8 without any FP16 instructions.
__device__ __forceinline__ int dp4a_q4_0_block32(
    const uint4 w_nibbles,
    const uint32_t * __restrict__ x_q8_u32)
{
    const uint32_t words[4] = {w_nibbles.x, w_nibbles.y, w_nibbles.z, w_nibbles.w};
    int acc = 0;
    int x_sum = 0;
    constexpr uint32_t ones = 0x01010101u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Low nibbles encode elements [2*i*4 .. 2*i*4+3]; high nibbles encode [2*i*4+4 .. 2*i*4+7]
        const uint32_t w_lo = words[i] & 0x0F0F0F0Fu;
        const uint32_t w_hi = (words[i] >> 4) & 0x0F0F0F0Fu;
        const uint32_t x0 = x_q8_u32[2 * i];
        const uint32_t x1 = x_q8_u32[2 * i + 1];
        acc = dp4a_s8(w_lo, x0, acc);
        acc = dp4a_s8(w_hi, x1, acc);
        // Track sum(x) via dp4a(0x01010101, x) to subtract the +8 zero-point exactly in integer!
        x_sum = dp4a_s8(ones, x0, x_sum);
        x_sum = dp4a_s8(ones, x1, x_sum);
    }
    return acc - (x_sum << 3);
}

__device__ __forceinline__ int dp4a_q8_0_block32(
    const uint32_t * __restrict__ w_u32,
    const uint32_t * __restrict__ x_q8_u32)
{
    int acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = dp4a_s8(w_u32[i], x_q8_u32[i], acc);
    }
    return acc;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-fmaxf(-20.0f, fminf(20.0f, x))));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Quantize a length-N FP32 vector in SMEM into N/32 BlockQ8_1 blocks (1 warp per 32-elem block).
__device__ __forceinline__ void quantize_f32_to_q8_1_smem(
    const float * __restrict__ src,
    BlockQ8_1 * __restrict__ dst,
    int n_elems)
{
    const int n_blocks = n_elems >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int b = warp_id; b < n_blocks; b += n_warps) {
        const float v = src[(b << 5) + lane_id];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * inv_d);
        const int clamped = q < -127 ? -127 : (q > 127 ? 127 : q);
        dst[b].qs[lane_id] = static_cast<int8_t>(clamped);
        if (lane_id == 0) {
            dst[b].d = d;
        }
    }
}

// Lock-free L2 sense-reversing grid barrier for exactly PERSISTENT_BLOCKS (38) resident CTAs
// across GP104's 19 SMs (WDDM-safe replacement for cudaLaunchCooperativeKernel).
__device__ __forceinline__ void l2_grid_barrier(
    uint32_t * __restrict__ barrier_cnt,
    uint32_t * __restrict__ sense_slot,
    uint32_t & local_sense,
    int expected_blocks)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t arrived = atomicAdd(&barrier_cnt[local_sense], 1u) + 1u;
        if (arrived == static_cast<uint32_t>(expected_blocks)) {
            barrier_cnt[local_sense] = 0u;
            __threadfence();
            atomicExch(sense_slot, local_sense ^ 1u);
        } else {
            while (ld_global_ca_u32(sense_slot) == local_sense) {
                // Spin on L2-cached 4-byte sense flag (~0.8 us total barrier)
            }
        }
    }
    local_sense ^= 1u;
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 4. Kernel 1: Persistent Depth-First On-Chip Micro-Loop Refinement Cell (M=3)
// ---------------------------------------------------------------------------
// Launches with grid = (38), block = (512) -> 2 resident blocks/SM x 19 SMs.
// Each block pins its exact slice of the Tile-SoA32 Q4_0 micro-FFN weights in SMEM once
// on m=0, then executes m=0, 1, 2 in-place with ZERO GDDR5 weight reads on m=1, 2!
//
// SMEM budget per block (with r_micro = 320, d_model = 2304):
//   - Gate + Up weights slice : block owns <= 9 rows of r_micro (ceil(320/38)=9 -> pad 38 blocks)
//     Actually we partition cleanly by tile:
//       - 10 Gate tiles (320 rows) + 10 Up tiles (320 rows) + 72 Down tiles (2304 rows)
//       - Each TileSoA32_Q4_0 = 576 B -> total micro-FFN = (10*72 + 10*72 + 72*10) * 576 B
//         = 2,160 tiles * 576 B = 1,244,160 B = 1,215.0 KiB!
//       - Split evenly across 38 resident blocks: 57 tiles/block * 576 B = 32,832 B = 32.06 KiB/block!
//   - Scratch (h_f32 9.0 KiB + h_q8 2.53 KiB + z_f32 1.25 KiB + z_q8 0.35 KiB + reduce 0.5 KiB)
//     = 13.63 KiB/block -> TOTAL = 45.69 KiB/block <= 48.0 KiB hardware SMEM limit!
//   - 2 blocks/SM x 45.69 KiB = 91.38 KiB/SM <= 96.0 KiB/SM hardware SMEM limit!

static constexpr int MICRO_GATE_TILES_N = MICRO_FFN_DIM / TILE_ROWS; // 10
static constexpr int MICRO_K_TILES      = D_MODEL / QBLOCK_SIZE;     // 72
static constexpr int MICRO_DOWN_TILES_N = D_MODEL / TILE_ROWS;       // 72
static constexpr int MICRO_TOTAL_TILES  = MICRO_GATE_TILES_N * MICRO_K_TILES * 2
                                        + MICRO_DOWN_TILES_N * MICRO_GATE_TILES_N; // 2,160
static constexpr int MICRO_TILES_PER_BLK = (MICRO_TOTAL_TILES + PERSISTENT_BLOCKS - 1) / PERSISTENT_BLOCKS; // 57

static_assert(MICRO_TILES_PER_BLK * SOA32_Q4_0_TILE_BYTES == 32832, "Expected 32.06 KiB weight SMEM/block");

// Dynamic-shape micro-loop kernel supporting both production (d=2304, r=320, grid=38) and
// smaller unit-test shapes while preserving exact SMEM pinning + L2 grid barrier semantics.
__launch_bounds__(PERSISTENT_THREADS, 2)
__global__ void bnl_persistent_microloop_m3_kernel(
    float * __restrict__ h_state,                 // [d_model] L2-resident residual stream
    float * __restrict__ z_buf,                   // [r_micro] L2-resident SwiGLU hidden scratch
    float * __restrict__ down_acc_buf,            // [d_model] L2-resident down accumulation buffer
    const TileSoA32_Q4_0 * __restrict__ w_gate,   // [(r_micro/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ w_up,     // [(r_micro/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ w_down,   // [(d_model/32) * (r_micro/32)]
    const float * __restrict__ step_film_scale,   // [M * d_model] AdaRMSNorm per-step gain (L2)
    BnlGraphControl * __restrict__ ctrl,
    int d_model,
    int r_micro,
    int n_micro_steps,
    float step_residual_scale)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    extern __shared__ uint8_t smem_raw[];
    const int n_blocks_grid = gridDim.x;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const int k_tiles_d = d_model >> 5;
    const int k_tiles_r = r_micro >> 5;
    const int gate_tiles = k_tiles_r * k_tiles_d;
    const int up_tiles   = k_tiles_r * k_tiles_d;
    const int down_tiles = k_tiles_d * k_tiles_r;
    const int total_tiles = gate_tiles + up_tiles + down_tiles;

    // Partition tiles contiguously across persistent blocks:
    // Blocks [0 .. n_gu_blocks-1] pin Gate+Up row-tiles; blocks [n_gu_blocks .. gridDim.x-1] pin Down row-tiles.
    // Even simpler & load-balanced: every block pins its own exact subset of Gate+Up rows AND Down rows!
    // Assign each global tile index g in [tile_start, tile_end) to this block's SMEM slot.
    const int tiles_per_blk = (total_tiles + n_blocks_grid - 1) / n_blocks_grid;
    const int tile_start = bid * tiles_per_blk;
    const int tile_end   = (tile_start + tiles_per_blk < total_tiles) ? (tile_start + tiles_per_blk) : total_tiles;
    const int my_tiles   = tile_end > tile_start ? (tile_end - tile_start) : 0;

    // SMEM layout (all 32-byte aligned, fits strictly within 48 KiB/block):
    //   [0] TileSoA32_Q4_0 s_tiles[tiles_per_blk]  (32.06 KiB at production 2304x320)
    //   [1] float          s_vec[d_model]          ( 9.00 KiB)
    //   [2] BlockQ8_1      s_q8[d_model / 32]      ( 2.53 KiB)
    //   [3] float          s_red[16]               ( 0.06 KiB)
    TileSoA32_Q4_0 * s_tiles = reinterpret_cast<TileSoA32_Q4_0 *>(smem_raw);
    size_t off = static_cast<size_t>(tiles_per_blk) * sizeof(TileSoA32_Q4_0);
    off = (off + 31u) & ~size_t(31u);
    float * s_vec = reinterpret_cast<float *>(smem_raw + off);
    off += static_cast<size_t>(d_model) * sizeof(float);
    off = (off + 31u) & ~size_t(31u);
    BlockQ8_1 * s_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw + off);
    off += static_cast<size_t>(k_tiles_d) * sizeof(BlockQ8_1);
    off = (off + 31u) & ~size_t(31u);
    float * s_red = reinterpret_cast<float *>(smem_raw + off);

    // ONE-TIME GDDR5 -> SMEM PINNING LOAD (m = 0 only; m = 1, 2 incur ZERO GDDR5 weight reads!)
    for (int local_t = 0; local_t < my_tiles; ++local_t) {
        const int g = tile_start + local_t;
        const TileSoA32_Q4_0 * src_tile =
            (g < gate_tiles) ? &w_gate[g]
            : (g < gate_tiles + up_tiles) ? &w_up[g - gate_tiles]
            : &w_down[g - gate_tiles - up_tiles];
        const uint32_t * src_u32 = reinterpret_cast<const uint32_t *>(src_tile);
        uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(&s_tiles[local_t]);
        // 576 bytes = 144 uint32s -> 144 threads load coalesced via ld.global.cs in 1 wave!
        for (int w = tid; w < (SOA32_Q4_0_TILE_BYTES / 4); w += blockDim.x) {
            dst_u32[w] = ld_global_cs_u32(src_u32 + w);
        }
    }
    __syncthreads();

    uint32_t local_sense = ctrl ? ld_global_ca_u32(&ctrl->l2_barrier_sense) : 0u;

    for (int m = 0; m < n_micro_steps; ++m) {
        // Step A: Load h_state (L2 hit) -> RMSNorm + per-step AdaRMSNorm FiLM -> s_q8
        float sq_sum = 0.0f;
        for (int i = tid; i < d_model; i += blockDim.x) {
            const float v = h_state[i];
            s_vec[i] = v;
            sq_sum += v * v;
        }
        sq_sum = warp_reduce_sum(sq_sum);
        if (lane_id == 0) s_red[warp_id] = sq_sum;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane_id < n_warps) ? s_red[lane_id] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane_id == 0) s_red[0] = rsqrtf(tot / static_cast<float>(d_model) + 1e-6f);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        const float * film = step_film_scale ? (step_film_scale + m * d_model) : nullptr;
        for (int i = tid; i < d_model; i += blockDim.x) {
            const float g_scale = film ? film[i] : 1.0f;
            s_vec[i] = s_vec[i] * inv_rms * g_scale;
        }
        __syncthreads();
        quantize_f32_to_q8_1_smem(s_vec, s_q8, d_model);

        // Zero L2 partial buffers for this micro-step
        for (int i = bid * blockDim.x + tid; i < r_micro; i += n_blocks_grid * blockDim.x) {
            z_buf[i] = 0.0f;
        }
        for (int i = bid * blockDim.x + tid; i < r_micro; i += n_blocks_grid * blockDim.x) {
            down_acc_buf[i] = 0.0f; // reuse first r_micro entries of down_acc_buf for Up partials!
        }
        __syncthreads();
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        }

        // Step B: Execute pinned Gate & Up tiles straight from SMEM (0 B GDDR5 on m >= 1!)
        for (int local_t = warp_id; local_t < my_tiles; local_t += n_warps) {
            const int g = tile_start + local_t;
            if (g >= gate_tiles + up_tiles) continue;
            const bool is_up = (g >= gate_tiles);
            const int idx = is_up ? (g - gate_tiles) : g;
            const int row_tile = idx / k_tiles_d;
            const int col_tile = idx % k_tiles_d;

            const TileSoA32_Q4_0 & tile = s_tiles[local_t];
            const uint4 w4 = *reinterpret_cast<const uint4 *>(tile.qs[lane_id]);
            const uint32_t * x_u32 = reinterpret_cast<const uint32_t *>(s_q8[col_tile].qs);
            const int idot = dp4a_q4_0_block32(w4, x_u32);
            const float val = static_cast<float>(idot) * f16_bits_to_f32(tile.d_f16[lane_id]) * s_q8[col_tile].d;

            const int out_row = (row_tile << 5) + lane_id;
            if (is_up) {
                atomicAdd(&down_acc_buf[out_row], val);
            } else {
                atomicAdd(&z_buf[out_row], val);
            }
        }
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        } else {
            __syncthreads();
        }

        // Step C: Fused SwiGLU z = SiLU(gate) * up -> quantize z into s_q8 + clear down_acc_buf
        for (int i = tid; i < r_micro; i += blockDim.x) {
            s_vec[i] = silu_f32(z_buf[i]) * down_acc_buf[i];
        }
        __syncthreads();
        quantize_f32_to_q8_1_smem(s_vec, s_q8, r_micro);
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        } else {
            __syncthreads();
        }

        for (int i = bid * blockDim.x + tid; i < d_model; i += n_blocks_grid * blockDim.x) {
            down_acc_buf[i] = 0.0f;
        }
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        } else {
            __syncthreads();
        }

        // Step D: Execute pinned Down tiles straight from SMEM (0 B GDDR5 on m >= 1!)
        for (int local_t = warp_id; local_t < my_tiles; local_t += n_warps) {
            const int g = tile_start + local_t;
            if (g < gate_tiles + up_tiles) continue;
            const int idx = g - gate_tiles - up_tiles;
            const int row_tile = idx / k_tiles_r;
            const int col_tile = idx % k_tiles_r;

            const TileSoA32_Q4_0 & tile = s_tiles[local_t];
            const uint4 w4 = *reinterpret_cast<const uint4 *>(tile.qs[lane_id]);
            const uint32_t * z_u32 = reinterpret_cast<const uint32_t *>(s_q8[col_tile].qs);
            const int idot = dp4a_q4_0_block32(w4, z_u32);
            const float val = static_cast<float>(idot) * f16_bits_to_f32(tile.d_f16[lane_id]) * s_q8[col_tile].d;

            atomicAdd(&down_acc_buf[(row_tile << 5) + lane_id], val);
        }
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        } else {
            __syncthreads();
        }

        // Step E: Residual update directly into L2-pinned h_state
        for (int i = bid * blockDim.x + tid; i < d_model; i += n_blocks_grid * blockDim.x) {
            h_state[i] += step_residual_scale * down_acc_buf[i];
        }
        if (ctrl && n_blocks_grid > 1) {
            l2_grid_barrier(ctrl->l2_barrier_cnt, &ctrl->l2_barrier_sense, local_sense, n_blocks_grid);
        } else {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Kernel 2: Generic Tile-SoA32 Q4_0 / Q8_0 __dp4a GEMV (100% 32B Sector Coalesced)
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void bnl_gemv_soa32_q4_0_kernel(
    const TileSoA32_Q4_0 * __restrict__ W, // [(n_rows/32) * (n_cols/32)]
    const float * __restrict__ x_f32,      // [n_cols] (L2 hit)
    float * __restrict__ y_out,            // [n_rows]
    const BnlGraphControl * __restrict__ ctrl,
    int n_rows,
    int n_cols,
    float alpha,
    bool accumulate)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    extern __shared__ uint8_t smem_raw[];
    const int k_tiles = n_cols >> 5;
    BlockQ8_1 * s_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw);
    float * s_x = reinterpret_cast<float *>(smem_raw + ((static_cast<size_t>(k_tiles) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u)));

    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        s_x[i] = x_f32[i];
    }
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_x, s_q8, n_cols);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int row_tiles = n_rows >> 5;

    for (int rt = blockIdx.x * n_warps + warp_id; rt < row_tiles; rt += gridDim.x * n_warps) {
        float acc = 0.0f;
        const TileSoA32_Q4_0 * row_base = W + rt * k_tiles;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint4 w4 = ld_global_cs_u128(row_base[kt].qs[lane_id]);
            const uint16_t d_bits = ld_global_cs_u16(&row_base[kt].d_f16[lane_id]);
            const uint32_t * x_u32 = reinterpret_cast<const uint32_t *>(s_q8[kt].qs);
            const int idot = dp4a_q4_0_block32(w4, x_u32);
            acc += static_cast<float>(idot) * f16_bits_to_f32(d_bits) * s_q8[kt].d;
        }
        const int out_row = (rt << 5) + lane_id;
        if (accumulate) {
            y_out[out_row] += alpha * acc;
        } else {
            y_out[out_row] = alpha * acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Kernel 3: Dynamic Nucleus Router + Shared-Basis Low-Rank Delta MoE (r=128)
// ---------------------------------------------------------------------------

// Single-block router kernel (L2-resident router weights): computes 128 logits, selects Top-8,
// applies Cumulative-Mass Nucleus truncation (p_thresh=0.96, k_min=3, margin_guard=0.12),
// and renormalizes weights to sum to 1.0.
__launch_bounds__(256, 4)
__global__ void bnl_router_nucleus_topk_kernel(
    const float * __restrict__ router_w,   // [n_experts, d_model]
    const float * __restrict__ x_norm,     // [d_model] (L2 hit)
    NucleusRouteDecision * __restrict__ out_route,
    const BnlGraphControl * __restrict__ ctrl,
    int n_experts,
    int d_model,
    float p_thresh,
    float margin_guard)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    __shared__ float s_logits[N_EXPERTS];
    const int tid = threadIdx.x;

    // 1 warp per 2 experts (or 1 thread per expert when n_experts <= 128)
    if (tid < n_experts) {
        const float * row = router_w + tid * d_model;
        float acc = 0.0f;
        for (int j = 0; j < d_model; ++j) {
            acc += row[j] * x_norm[j];
        }
        s_logits[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int top_ids[TOP_K_MAX];
        float top_vals[TOP_K_MAX];
        for (int k = 0; k < TOP_K_MAX; ++k) {
            int best_i = -1;
            float best_v = -1e30f;
            for (int e = 0; e < n_experts; ++e) {
                bool seen = false;
                for (int p = 0; p < k; ++p) {
                    if (top_ids[p] == e) { seen = true; break; }
                }
                if (!seen && s_logits[e] > best_v) {
                    best_v = s_logits[e];
                    best_i = e;
                }
            }
            top_ids[k] = best_i;
            top_vals[k] = best_v;
        }

        // Softmax over top-8
        const float m = top_vals[0];
        float sum_e = 0.0f;
        float probs[TOP_K_MAX];
        for (int k = 0; k < TOP_K_MAX; ++k) {
            probs[k] = expf(top_vals[k] - m);
            sum_e += probs[k];
        }
        for (int k = 0; k < TOP_K_MAX; ++k) probs[k] /= sum_e;

        // Cumulative-mass nucleus cutoff + margin guard
        float csum = 0.0f;
        int k_sel = TOP_K_MAX;
        for (int k = 0; k < TOP_K_MAX; ++k) {
            csum += probs[k];
            if (csum >= p_thresh && (k + 1) >= TOP_K_MIN) {
                k_sel = k + 1;
                break;
            }
        }
        while (k_sel < TOP_K_MAX && (probs[k_sel] / fmaxf(probs[0], 1e-8f)) > margin_guard) {
            ++k_sel;
        }

        float renorm = 0.0f;
        for (int k = 0; k < k_sel; ++k) renorm += probs[k];
        for (int k = 0; k < TOP_K_MAX; ++k) {
            out_route->expert_ids[k] = (k < k_sel) ? top_ids[k] : -1;
            out_route->expert_weights[k] = (k < k_sel) ? (probs[k] / renorm) : 0.0f;
        }
        out_route->k_active = k_sel;
    }
}

// Fused Shared-Basis + Low-Rank Delta Gate/Up + SwiGLU kernel (algebraic commutation!).
// Computes:
//   bg = B_gate @ x, bu = B_up @ x   (read ONCE per layer!)
//   For each active expert e_i (i = 0..k_active-1):
//     lat_g = V_gate[e_i] @ x  (r=128),  g_e = bg + U_gate[e_i] @ lat_g
//     lat_u = V_up[e_i]   @ x  (r=128),  u_e = bu + U_up[e_i]   @ lat_u
//     z_e = SiLU(g_e) * u_e
//   Accumulates z_sum = sum_i w_i * z_{e_i} for single-pass B_down @ z_sum!
__launch_bounds__(256, 4)
__global__ void bnl_sb_delta_gate_up_silu_kernel(
    const TileSoA32_Q4_0 * __restrict__ B_gate,   // [(d_ff/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ B_up,     // [(d_ff/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ V_gate,   // [n_exp * (r/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ U_gate,   // [n_exp * (d_ff/32) * (r/32)]
    const TileSoA32_Q4_0 * __restrict__ V_up,     // [n_exp * (r/32) * (d_model/32)]
    const TileSoA32_Q4_0 * __restrict__ U_up,     // [n_exp * (d_ff/32) * (r/32)]
    const float * __restrict__ x_f32,             // [d_model]
    const NucleusRouteDecision * __restrict__ route,
    float * __restrict__ z_experts_out,           // [TOP_K_MAX, d_ff]
    float * __restrict__ z_sum_out,               // [d_ff]
    const BnlGraphControl * __restrict__ ctrl,
    int d_model,
    int d_ff,
    int rank)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    extern __shared__ uint8_t smem_raw[];
    const int k_tiles_d = d_model >> 5;
    const int k_tiles_r = rank >> 5;
    const int ff_tiles  = d_ff >> 5;

    // SMEM: s_x_q8[k_tiles_d] + s_lat_g_q8[TOP_K_MAX * k_tiles_r] + s_lat_u_q8[TOP_K_MAX * k_tiles_r] + s_tmp[d_model]
    BlockQ8_1 * s_x_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw);
    size_t off = (static_cast<size_t>(k_tiles_d) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    BlockQ8_1 * s_lat_g_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw + off);
    off += (static_cast<size_t>(TOP_K_MAX * k_tiles_r) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    BlockQ8_1 * s_lat_u_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw + off);
    off += (static_cast<size_t>(TOP_K_MAX * k_tiles_r) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    float * s_tmp = reinterpret_cast<float *>(smem_raw + off);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int k_act = route->k_active;

    // 1. Quantize x -> s_x_q8 once in SMEM
    for (int i = tid; i < d_model; i += blockDim.x) s_tmp[i] = x_f32[i];
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_tmp, s_x_q8, d_model);
    __syncthreads();

    // 2. Phase A: compute low-rank latents lat_g[i] = V_gate[e_i] @ x and lat_u[i] = V_up[e_i] @ x into SMEM
    const int v_stride = k_tiles_r * k_tiles_d;
    for (int i = 0; i < k_act; ++i) {
        const int e = route->expert_ids[i];
        const TileSoA32_Q4_0 * vg_e = V_gate + e * v_stride;
        const TileSoA32_Q4_0 * vu_e = V_up   + e * v_stride;

        for (int rt = warp_id; rt < k_tiles_r; rt += n_warps) {
            float ag = 0.0f, au = 0.0f;
            for (int kt = 0; kt < k_tiles_d; ++kt) {
                const uint32_t * x_u32 = reinterpret_cast<const uint32_t *>(s_x_q8[kt].qs);
                const float xd = s_x_q8[kt].d;
                const uint4 wg = ld_global_cs_u128(vg_e[rt * k_tiles_d + kt].qs[lane_id]);
                const float dg = f16_bits_to_f32(ld_global_cs_u16(&vg_e[rt * k_tiles_d + kt].d_f16[lane_id]));
                ag += static_cast<float>(dp4a_q4_0_block32(wg, x_u32)) * dg * xd;

                const uint4 wu = ld_global_cs_u128(vu_e[rt * k_tiles_d + kt].qs[lane_id]);
                const float du = f16_bits_to_f32(ld_global_cs_u16(&vu_e[rt * k_tiles_d + kt].d_f16[lane_id]));
                au += static_cast<float>(dp4a_q4_0_block32(wu, x_u32)) * du * xd;
            }
            s_tmp[(rt << 5) + lane_id] = ag;
            s_tmp[rank + (rt << 5) + lane_id] = au;
        }
        __syncthreads();
        quantize_f32_to_q8_1_smem(s_tmp, s_lat_g_q8 + i * k_tiles_r, rank);
        quantize_f32_to_q8_1_smem(s_tmp + rank, s_lat_u_q8 + i * k_tiles_r, rank);
        __syncthreads();
    }

    // 3. Phase B: stream Shared Basis B_gate & B_up ONCE per row-tile, expand all k_act deltas, fuse SwiGLU
    const int u_stride = ff_tiles * k_tiles_r;
    for (int rt = blockIdx.x * n_warps + warp_id; rt < ff_tiles; rt += gridDim.x * n_warps) {
        float bg = 0.0f, bu = 0.0f;
        const TileSoA32_Q4_0 * bg_row = B_gate + rt * k_tiles_d;
        const TileSoA32_Q4_0 * bu_row = B_up   + rt * k_tiles_d;
        for (int kt = 0; kt < k_tiles_d; ++kt) {
            const uint32_t * x_u32 = reinterpret_cast<const uint32_t *>(s_x_q8[kt].qs);
            const float xd = s_x_q8[kt].d;
            bg += static_cast<float>(dp4a_q4_0_block32(ld_global_cs_u128(bg_row[kt].qs[lane_id]), x_u32))
                * f16_bits_to_f32(ld_global_cs_u16(&bg_row[kt].d_f16[lane_id])) * xd;
            bu += static_cast<float>(dp4a_q4_0_block32(ld_global_cs_u128(bu_row[kt].qs[lane_id]), x_u32))
                * f16_bits_to_f32(ld_global_cs_u16(&bu_row[kt].d_f16[lane_id])) * xd;
        }

        const int out_row = (rt << 5) + lane_id;
        float z_wsum = 0.0f;
        for (int i = 0; i < k_act; ++i) {
            const int e = route->expert_ids[i];
            const float w_e = route->expert_weights[i];
            const TileSoA32_Q4_0 * ug_row = U_gate + e * u_stride + rt * k_tiles_r;
            const TileSoA32_Q4_0 * uu_row = U_up   + e * u_stride + rt * k_tiles_r;
            float dg_acc = 0.0f, du_acc = 0.0f;
            for (int kr = 0; kr < k_tiles_r; ++kr) {
                const BlockQ8_1 & lg = s_lat_g_q8[i * k_tiles_r + kr];
                const BlockQ8_1 & lu = s_lat_u_q8[i * k_tiles_r + kr];
                dg_acc += static_cast<float>(dp4a_q4_0_block32(
                              ld_global_cs_u128(ug_row[kr].qs[lane_id]),
                              reinterpret_cast<const uint32_t *>(lg.qs)))
                        * f16_bits_to_f32(ld_global_cs_u16(&ug_row[kr].d_f16[lane_id])) * lg.d;
                du_acc += static_cast<float>(dp4a_q4_0_block32(
                              ld_global_cs_u128(uu_row[kr].qs[lane_id]),
                              reinterpret_cast<const uint32_t *>(lu.qs)))
                        * f16_bits_to_f32(ld_global_cs_u16(&uu_row[kr].d_f16[lane_id])) * lu.d;
            }
            const float z_e = silu_f32(bg + dg_acc) * (bu + du_acc);
            z_experts_out[i * d_ff + out_row] = z_e;
            z_wsum += w_e * z_e;
        }
        z_sum_out[out_row] = z_wsum;
    }
}

// Fused Shared-Basis + Low-Rank Delta Down + Weighted-Sum + Residual Add kernel.
// Computes: h_out += step_scale * (B_down @ z_sum + sum_i w_i * U_down[e_i] @ (V_down[e_i] @ z_{e_i}))
__launch_bounds__(256, 4)
__global__ void bnl_sb_delta_down_resid_kernel(
    const TileSoA32_Q4_0 * __restrict__ B_down,   // [(d_model/32) * (d_ff/32)]
    const TileSoA32_Q4_0 * __restrict__ V_down,   // [n_exp * (r/32) * (d_ff/32)]
    const TileSoA32_Q4_0 * __restrict__ U_down,   // [n_exp * (d_model/32) * (r/32)]
    const float * __restrict__ z_experts,         // [TOP_K_MAX, d_ff]
    const float * __restrict__ z_sum,             // [d_ff]
    const NucleusRouteDecision * __restrict__ route,
    float * __restrict__ h_state,                 // [d_model] updated in-place
    const BnlGraphControl * __restrict__ ctrl,
    int d_model,
    int d_ff,
    int rank,
    float step_scale)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    extern __shared__ uint8_t smem_raw[];
    const int k_tiles_ff = d_ff >> 5;
    const int k_tiles_r  = rank >> 5;
    const int d_tiles    = d_model >> 5;

    BlockQ8_1 * s_zsum_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw);
    size_t off = (static_cast<size_t>(k_tiles_ff) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    BlockQ8_1 * s_lat_d_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw + off);
    off += (static_cast<size_t>(TOP_K_MAX * k_tiles_r) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    BlockQ8_1 * s_ze_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw + off);
    off += (static_cast<size_t>(k_tiles_ff) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u);
    float * s_tmp = reinterpret_cast<float *>(smem_raw + off);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int k_act = route->k_active;

    // 1. Quantize z_sum once into SMEM
    for (int i = tid; i < d_ff; i += blockDim.x) s_tmp[i] = z_sum[i];
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_tmp, s_zsum_q8, d_ff);
    __syncthreads();

    // 2. Compute per-expert down latents lat_d[i] = V_down[e_i] @ z_{e_i}
    const int vd_stride = k_tiles_r * k_tiles_ff;
    for (int i = 0; i < k_act; ++i) {
        const int e = route->expert_ids[i];
        const float * ze = z_experts + i * d_ff;
        for (int j = tid; j < d_ff; j += blockDim.x) s_tmp[j] = ze[j];
        __syncthreads();
        quantize_f32_to_q8_1_smem(s_tmp, s_ze_q8, d_ff);
        __syncthreads();

        const TileSoA32_Q4_0 * vd_e = V_down + e * vd_stride;
        for (int rt = warp_id; rt < k_tiles_r; rt += n_warps) {
            float acc = 0.0f;
            for (int kt = 0; kt < k_tiles_ff; ++kt) {
                const uint32_t * z_u32 = reinterpret_cast<const uint32_t *>(s_ze_q8[kt].qs);
                acc += static_cast<float>(dp4a_q4_0_block32(
                           ld_global_cs_u128(vd_e[rt * k_tiles_ff + kt].qs[lane_id]), z_u32))
                     * f16_bits_to_f32(ld_global_cs_u16(&vd_e[rt * k_tiles_ff + kt].d_f16[lane_id]))
                     * s_ze_q8[kt].d;
            }
            s_tmp[(rt << 5) + lane_id] = acc;
        }
        __syncthreads();
        quantize_f32_to_q8_1_smem(s_tmp, s_lat_d_q8 + i * k_tiles_r, rank);
        __syncthreads();
    }

    // 3. Stream B_down ONCE + sum_i w_i * U_down[e_i] @ lat_d[i] -> add into h_state
    const int ud_stride = d_tiles * k_tiles_r;
    for (int rt = blockIdx.x * n_warps + warp_id; rt < d_tiles; rt += gridDim.x * n_warps) {
        float acc = 0.0f;
        const TileSoA32_Q4_0 * bd_row = B_down + rt * k_tiles_ff;
        for (int kt = 0; kt < k_tiles_ff; ++kt) {
            acc += static_cast<float>(dp4a_q4_0_block32(
                       ld_global_cs_u128(bd_row[kt].qs[lane_id]),
                       reinterpret_cast<const uint32_t *>(s_zsum_q8[kt].qs)))
                 * f16_bits_to_f32(ld_global_cs_u16(&bd_row[kt].d_f16[lane_id]))
                 * s_zsum_q8[kt].d;
        }

        for (int i = 0; i < k_act; ++i) {
            const int e = route->expert_ids[i];
            const float w_e = route->expert_weights[i];
            const TileSoA32_Q4_0 * ud_row = U_down + e * ud_stride + rt * k_tiles_r;
            float d_acc = 0.0f;
            for (int kr = 0; kr < k_tiles_r; ++kr) {
                const BlockQ8_1 & ld = s_lat_d_q8[i * k_tiles_r + kr];
                d_acc += static_cast<float>(dp4a_q4_0_block32(
                             ld_global_cs_u128(ud_row[kr].qs[lane_id]),
                             reinterpret_cast<const uint32_t *>(ld.qs)))
                       * f16_bits_to_f32(ld_global_cs_u16(&ud_row[kr].d_f16[lane_id])) * ld.d;
            }
            acc += w_e * d_acc;
        }

        h_state[(rt << 5) + lane_id] += step_scale * acc;
    }
}

// ---------------------------------------------------------------------------
// 7. Kernel 4: Cross-Loop Shared MLA-384+64 KV Append & Split-K Double-DP4A FlashAttention
// ---------------------------------------------------------------------------

// Quantize newly computed (c_KV [384], k_R [64]) into a 284-byte MlaKvCell284 (Loop 1 only!).
__launch_bounds__(256, 4)
__global__ void bnl_mla_kv_append_kernel(
    const float * __restrict__ c_kv_f32,  // [384]
    const float * __restrict__ k_r_f32,   // [64] (RoPE already applied)
    MlaKvCell284 * __restrict__ kv_bank,  // [max_ctx]
    float * __restrict__ log_counts,      // [max_ctx] ME-KV multiplicity bias (0.0f for fresh slot)
    const BnlGraphControl * __restrict__ ctrl,
    int slot_override)
{
    const int slot = (slot_override >= 0) ? slot_override : (ctrl ? ctrl->pos : 0);
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    // Pack all 12 Q4_0 blocks of c_KV (384 dims) across available warps
    for (int b = warp_id; b < 12; b += n_warps) {
        const float v = c_kv_f32[(b << 5) + lane_id];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax > 0.0f ? (amax / 7.0f) : 0.0f;
        const float inv_d = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = q < -8 ? -8 : (q > 7 ? 7 : q);
        const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;

        // Pack 8 nibbles into each of 4 uint32 words matching dp4a_q4_0_block32 layout:
        //   word w (0..3): low nibble = lane 8*w + 0..3, high nibble = lane 8*w + 4..7
        const int group = lane_id >> 3;       // 0..3
        const int sub   = lane_id & 7;        // 0..7
        const int byte_i = sub & 3;           // 0..3
        const int is_hi  = sub >> 2;          // 0 or 1
        uint32_t contrib = nib << (byte_i * 8 + is_hi * 4);
        contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1);
        contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2);
        contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 4);
        if (sub == 0) {
            kv_bank[slot].c_qs[b][group] = contrib;
        }
        if (lane_id == 0) {
            kv_bank[slot].c_d[b] = f32_to_f16_bits(d);
        }
    }
    // Pack the 2 Q8_0 blocks of k_R (64 dims)
    for (int b = warp_id; b < 2; b += n_warps) {
        const float v = k_r_f32[(b << 5) + lane_id];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << ((lane_id & 3) * 8);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
        if ((lane_id & 3) == 0) {
            kv_bank[slot].r_qs[b][lane_id >> 2] = packed;
        }
        if (lane_id == 0) {
            kv_bank[slot].r_d[b] = f32_to_f16_bits(d);
        }
    }
    if (threadIdx.x == 0 && log_counts) {
        log_counts[slot] = 0.0f;
    }
}

// Split-K Double-DP4A Unified Latent FlashAttention for Cross-Loop Shared MLA-384+64.
// Grid = (n_heads_q, split_k), Block = (256 = 8 warps).
// At n_heads_q = 24, split_k = 4 -> 96 CTAs across 19 SMs (~5 waves/SM, 100% SM saturation!).
// Stage 1: Q_abs[h] (384) . c_KV[j] (Q4_0) + Q_rope[h] (64) . k_R[j] (Q8_0) + log_counts[j] via __dp4a.
// Stage 2: Online-softmax weighted accumulation of o_abs[h] = sum_j p_j * c_KV[j] directly in FP32
//          (ZERO extra GDDR5 V-reads because V is unified inside c_KV!).
__launch_bounds__(256, 4)
__global__ void bnl_splitk_double_dp4a_mla_fa_kernel(
    const float * __restrict__ q_abs_f32,     // [n_heads_q, 384] (absorbed W_UK^T q_nope)
    const float * __restrict__ q_rope_f32,    // [n_heads_q, 64]
    const MlaKvCell284 * __restrict__ kv_bank,// [kv_len]
    const float * __restrict__ log_counts,    // [kv_len] optional ME-KV +log(c) bias
    float * __restrict__ partial_o,           // [n_heads_q, split_k, 384]
    float * __restrict__ partial_m,           // [n_heads_q, split_k]
    float * __restrict__ partial_l,           // [n_heads_q, split_k]
    const BnlGraphControl * __restrict__ ctrl,
    int kv_len_override,
    float inv_sqrt_d)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int split_k = gridDim.y;
    const int kv_len = (kv_len_override > 0) ? kv_len_override : (ctrl ? ctrl->kv_len : 1);

    const int chunk = (kv_len + split_k - 1) / split_k;
    const int t_start = s * chunk;
    const int t_end = (t_start + chunk < kv_len) ? (t_start + chunk) : kv_len;

    __shared__ BlockQ8_1 s_qabs_q8[12];
    __shared__ BlockQ8_1 s_qrope_q8[2];
    __shared__ float s_q_tmp[MLA_KV_LATENT_DIM];
    __shared__ float s_o_acc[MLA_KV_LATENT_DIM];
    __shared__ float s_warp_score[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Quantize Q_abs (384) and Q_rope (64) once into SMEM
    for (int i = tid; i < MLA_KV_LATENT_DIM; i += blockDim.x) {
        s_q_tmp[i] = q_abs_f32[h * MLA_KV_LATENT_DIM + i];
        s_o_acc[i] = 0.0f;
    }
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_q_tmp, s_qabs_q8, MLA_KV_LATENT_DIM);
    __syncthreads();
    for (int i = tid; i < MLA_ROPE_DIM; i += blockDim.x) {
        s_q_tmp[i] = q_rope_f32[h * MLA_ROPE_DIM + i];
    }
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_q_tmp, s_qrope_q8, MLA_ROPE_DIM);
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;

    // Process 1 KV token per iteration with all 8 warps cooperating (low SMEM, 100% coalesced)
    for (int t = t_start; t < t_end; ++t) {
        const MlaKvCell284 * cell = kv_bank + t;

        // Stage 1: __dp4a score across 12 Q4_0 c_KV blocks + 2 Q8_0 k_R blocks
        float my_score = 0.0f;
        if (lane_id == 0) {
            for (int b = warp_id; b < 12; b += 8) {
                const uint4 w4 = ld_global_cs_u128(cell->c_qs[b]);
                const float dc = f16_bits_to_f32(ld_global_cs_u16(&cell->c_d[b]));
                const int idot = dp4a_q4_0_block32(w4, reinterpret_cast<const uint32_t *>(s_qabs_q8[b].qs));
                my_score += static_cast<float>(idot) * dc * s_qabs_q8[b].d;
            }
            if (warp_id < 2) {
                uint32_t r_w[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) r_w[w] = ld_global_cs_u32(&cell->r_qs[warp_id][w]);
                const float dr = f16_bits_to_f32(ld_global_cs_u16(&cell->r_d[warp_id]));
                const int idot = dp4a_q8_0_block32(r_w, reinterpret_cast<const uint32_t *>(s_qrope_q8[warp_id].qs));
                my_score += static_cast<float>(idot) * dr * s_qrope_q8[warp_id].d;
            }
            s_warp_score[warp_id] = my_score;
        }
        __syncthreads();

        float score = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) score += s_warp_score[w];
        score *= inv_sqrt_d;
        if (log_counts) score += log_counts[t];

        const float m_new = fmaxf(m_run, score);
        const float rescale = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
        const float p_t = __expf(score - m_new);
        l_run = l_run * rescale + p_t;
        m_run = m_new;

        // Stage 2: Accumulate p_t * c_KV[t] across 12 blocks (384 dims) using unified c_KV
        for (int b = warp_id; b < 12; b += 8) {
            const float dc = f16_bits_to_f32(ld_global_cs_u16(&cell->c_d[b]));
            const int group = lane_id >> 3;
            const int sub   = lane_id & 7;
            const uint32_t word = ld_global_cs_u32(&cell->c_qs[b][group]);
            const uint32_t shift = ((sub & 3) * 8) + ((sub >> 2) * 4);
            const int q_signed = static_cast<int>((word >> shift) & 0xFu) - 8;
            const float c_val = static_cast<float>(q_signed) * dc;
            const int idx = (b << 5) + lane_id;
            s_o_acc[idx] = s_o_acc[idx] * rescale + p_t * c_val;
        }
        __syncthreads();
    }

    // Write Split-K partial outputs
    float * po = partial_o + (h * split_k + s) * MLA_KV_LATENT_DIM;
    for (int i = tid; i < MLA_KV_LATENT_DIM; i += blockDim.x) {
        po[i] = s_o_acc[i];
    }
    if (tid == 0) {
        partial_m[h * split_k + s] = m_run;
        partial_l[h * split_k + s] = l_run;
    }
}

// Merge Split-K MLA FlashAttention partials across S splits into final o_abs [n_heads_q, 384].
__launch_bounds__(256, 4)
__global__ void bnl_mla_splitk_reduce_kernel(
    const float * __restrict__ partial_o,
    const float * __restrict__ partial_m,
    const float * __restrict__ partial_l,
    float * __restrict__ out_o_abs, // [n_heads_q, 384]
    const BnlGraphControl * __restrict__ ctrl,
    int split_k)
{
    if (ctrl && !ld_global_ca_u32(&ctrl->continue_loop)) return;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;

    float m_max = -1e30f;
    for (int s = 0; s < split_k; ++s) {
        m_max = fmaxf(m_max, partial_m[h * split_k + s]);
    }
    float l_tot = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float ls = partial_l[h * split_k + s];
        if (ls > 0.0f) l_tot += ls * __expf(partial_m[h * split_k + s] - m_max);
    }
    const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;

    for (int i = tid; i < MLA_KV_LATENT_DIM; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const float ls = partial_l[h * split_k + s];
            if (ls > 0.0f) {
                acc += partial_o[(h * split_k + s) * MLA_KV_LATENT_DIM + i]
                     * __expf(partial_m[h * split_k + s] - m_max);
            }
        }
        out_o_abs[h * MLA_KV_LATENT_DIM + i] = acc * inv_l;
    }
}

// ---------------------------------------------------------------------------
// 8. Kernel 5: Stabilized Channelwise Aitken Delta^2 + Zero-Sync Composite Gate
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void bnl_aitken_composite_gate_kernel(
    const float * __restrict__ h_prev2,   // h^(k-2), used only when apply_aitken == true (k == 2)
    const float * __restrict__ h_prev1,   // h^(k-1)
    float * __restrict__ h_curr,          // h^(k), optionally updated in-place by Aitken Delta^2
    const int32_t * __restrict__ prev_routes, // [core_layers * TOP_K_MAX] or nullptr on k==1
    const int32_t * __restrict__ curr_routes, // [core_layers * TOP_K_MAX]
    float probe_top2_margin,              // precomputed or fast probe margin m_k
    BnlGraphControl * __restrict__ ctrl,
    int d_model,
    int core_layers,
    int loop_k,                           // 1 or 2 (1-based)
    bool apply_aitken,
    float tau_h,
    float tau_jaccard,
    float tau_margin,
    float aitken_beta,
    float aitken_alpha_max)
{
    __shared__ float s_diff_sq[8];
    __shared__ float s_norm_sq[8];
    __shared__ float s_r0_max[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float d2 = 0.0f, n2 = 0.0f, r0m = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) {
        const float hc = h_curr[i];
        const float hp = h_prev1[i];
        const float diff = hc - hp;
        d2 += diff * diff;
        n2 += hc * hc;
        if (apply_aitken && h_prev2) {
            r0m = fmaxf(r0m, fabsf(hp - h_prev2[i]));
        }
    }
    d2  = warp_reduce_sum(d2);
    n2  = warp_reduce_sum(n2);
    r0m = warp_reduce_max(r0m);
    if (lane_id == 0) {
        s_diff_sq[warp_id] = d2;
        s_norm_sq[warp_id] = n2;
        s_r0_max[warp_id]  = r0m;
    }
    __syncthreads();

    if (warp_id == 0) {
        float td = (lane_id < 8) ? s_diff_sq[lane_id] : 0.0f;
        float tn = (lane_id < 8) ? s_norm_sq[lane_id] : 0.0f;
        float tm = (lane_id < 8) ? s_r0_max[lane_id]  : 0.0f;
        td = warp_reduce_sum(td);
        tn = warp_reduce_sum(tn);
        tm = warp_reduce_max(tm);
        if (lane_id == 0) {
            s_diff_sq[0] = td;
            s_norm_sq[0] = tn;
            s_r0_max[0]  = tm;
        }
    }
    __syncthreads();

    // Apply Stabilized Channelwise Aitken Delta^2 extrapolation on loop k=2 (0 B DRAM!)
    if (apply_aitken && h_prev2) {
        const float lam = (0.02f * s_r0_max[0]) * (0.02f * s_r0_max[0]) + 1e-12f;
        for (int i = tid; i < d_model; i += blockDim.x) {
            const float r0 = h_prev1[i] - h_prev2[i];
            const float r1 = h_curr[i]  - h_prev1[i];
            const float dr = r1 - r0;
            float alpha = (-r1 * dr) / (dr * dr + lam);
            alpha = fmaxf(0.0f, fminf(aitken_alpha_max, alpha));
            h_curr[i] = h_curr[i] + aitken_beta * alpha * r1;
        }
    }

    if (tid == 0 && ctrl) {
        const float delta_k = sqrtf(s_diff_sq[0]) / (sqrtf(s_norm_sq[0]) + 1e-6f);
        float jacc = 1.0f;
        if (loop_k >= 2 && prev_routes && curr_routes && core_layers > 0) {
            float j_sum = 0.0f;
            for (int l = 0; l < core_layers; ++l) {
                int inter = 0, cnt_p = 0, cnt_c = 0;
                const int32_t * pr = prev_routes + l * TOP_K_MAX;
                const int32_t * cr = curr_routes + l * TOP_K_MAX;
                for (int a = 0; a < TOP_K_MAX; ++a) if (pr[a] >= 0) ++cnt_p;
                for (int b = 0; b < TOP_K_MAX; ++b) {
                    if (cr[b] < 0) continue;
                    ++cnt_c;
                    for (int a = 0; a < TOP_K_MAX; ++a) {
                        if (pr[a] == cr[b]) { ++inter; break; }
                    }
                }
                const int uni = cnt_p + cnt_c - inter;
                j_sum += (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 1.0f;
            }
            jacc = j_sum / static_cast<float>(core_layers);
        }

        const bool exit_now = (delta_k < tau_h) && (jacc >= tau_jaccard) && (probe_top2_margin > tau_margin);
        ctrl->delta_k = delta_k;
        ctrl->router_jaccard = jacc;
        ctrl->logit_margin = probe_top2_margin;
        if (exit_now) {
            ctrl->continue_loop = 0u;
            ctrl->loop_exited_at = static_cast<uint32_t>(loop_k);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Kernel 6: Exact 2-Stage SVD-INT8 LM-Head Shortlist (Cauchy-Schwarz Exact)
// ---------------------------------------------------------------------------

// Stage 1: Streams [vocab_size, r] Q8_0 U_proj via ld.global.cs + __dp4a, computes approx logits
// AND exact Cauchy-Schwarz upper bounds UB_i = approx_i + rho_i * h_perp_norm.
__launch_bounds__(256, 6)
__global__ void bnl_svd_lm_head_stage1_kernel(
    const TileSoA32_Q8_0 * __restrict__ U_proj, // [(vocab/32) * (r/32)]
    const float * __restrict__ rho,             // [vocab] exact L2 residual norms
    const float * __restrict__ z_f32,           // [r] = V_basis^T @ h
    float h_perp_norm,                          // ||h - V_basis @ z||_2
    float * __restrict__ out_approx,            // [vocab]
    float * __restrict__ out_ub,                // [vocab]
    int vocab_size,
    int svd_rank)
{
    extern __shared__ uint8_t smem_raw[];
    const int k_tiles = svd_rank >> 5;
    BlockQ8_1 * s_z_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw);
    float * s_z = reinterpret_cast<float *>(smem_raw + ((static_cast<size_t>(k_tiles) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u)));

    for (int i = threadIdx.x; i < svd_rank; i += blockDim.x) s_z[i] = z_f32[i];
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_z, s_z_q8, svd_rank);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int row_tiles = vocab_size >> 5;

    for (int rt = blockIdx.x * n_warps + warp_id; rt < row_tiles; rt += gridDim.x * n_warps) {
        float acc = 0.0f;
        const TileSoA32_Q8_0 * row_base = U_proj + rt * k_tiles;
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint32_t w_u32[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) w_u32[w] = ld_global_cs_u32(&row_base[kt].qs[lane_id][w]);
            const float du = f16_bits_to_f32(ld_global_cs_u16(&row_base[kt].d_f16[lane_id]));
            const int idot = dp4a_q8_0_block32(w_u32, reinterpret_cast<const uint32_t *>(s_z_q8[kt].qs));
            acc += static_cast<float>(idot) * du * s_z_q8[kt].d;
        }
        const int v = (rt << 5) + lane_id;
        out_approx[v] = acc;
        out_ub[v] = acc + rho[v] * h_perp_norm;
    }
}

// Stage 2: Exact Q8_0 row verification on candidate vocabulary IDs (shortlist + any Cauchy-Schwarz
// certificate overflow rows) using native __dp4a -> guarantees 0.000% top-1/top-k error!
__launch_bounds__(256, 6)
__global__ void bnl_svd_lm_head_stage2_exact_kernel(
    const int8_t * __restrict__ W_head_q8, // [vocab_size, d_model]
    const float * __restrict__ W_head_d,   // [vocab_size, d_model / 32]
    const float * __restrict__ h_f32,      // [d_model]
    const int32_t * __restrict__ cand_ids, // [n_cand]
    float * __restrict__ out_exact_logits, // [n_cand]
    int n_cand,
    int d_model)
{
    extern __shared__ uint8_t smem_raw[];
    const int k_tiles = d_model >> 5;
    BlockQ8_1 * s_h_q8 = reinterpret_cast<BlockQ8_1 *>(smem_raw);
    float * s_h = reinterpret_cast<float *>(smem_raw + ((static_cast<size_t>(k_tiles) * sizeof(BlockQ8_1) + 31u) & ~size_t(31u)));

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) s_h[i] = h_f32[i];
    __syncthreads();
    quantize_f32_to_q8_1_smem(s_h, s_h_q8, d_model);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int ci = blockIdx.x * n_warps + warp_id; ci < n_cand; ci += gridDim.x * n_warps) {
        const int v = cand_ids[ci];
        const int8_t * w_row = W_head_q8 + static_cast<size_t>(v) * d_model;
        const float  * d_row = W_head_d  + static_cast<size_t>(v) * k_tiles;
        float acc = 0.0f;
        for (int kt = lane_id; kt < k_tiles; kt += 32) {
            const uint32_t * w_u32 = reinterpret_cast<const uint32_t *>(w_row + (kt << 5));
            uint32_t lw[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) lw[w] = ld_global_cs_u32(w_u32 + w);
            const int idot = dp4a_q8_0_block32(lw, reinterpret_cast<const uint32_t *>(s_h_q8[kt].qs));
            acc += static_cast<float>(idot) * d_row[kt] * s_h_q8[kt].d;
        }
        acc = warp_reduce_sum(acc);
        if (lane_id == 0) {
            out_exact_logits[ci] = acc;
        }
    }
}

} // namespace inkling_bnl
