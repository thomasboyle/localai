#pragma once

// Sync-Lattice ME-KV: CUDA kernels for packing 128-dim KV Keys into 16x16 NV12 macroblocks
// with an aligned balanced {0, 255} sync lattice, parsing NVENC Motion-Estimation-Only output
// (NV_ENC_H264_MV_DATA), verifying exact FP16 (K, V) cosine similarity, merging duplicates with
// log(c) multiplicity bias, and running log(c)-biased decode FlashAttention.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace nvenc_mekv {

static constexpr int HEAD_DIM        = 128;
static constexpr int MB_SIZE         = 16;
static constexpr int KEY_ROWS        = 8;
static constexpr int KEY_Q_MIN       = 64;
static constexpr int KEY_Q_MAX       = 192;
static constexpr int KEY_Q_CENTER    = 128;
static constexpr int QPEL_PER_MB     = 64; // 16 pixels * 4 quarter-pels/pixel

// Verified optimal 8x16 binary {0, 255} sync lattice (bit-identical to scripts/nvenc_mekv_sim.py):
//   - Every 4x4 sub-tile has exact 8 zeros + 8 255s -> 4x pyramid mean = 127.5 (zero coarse barrier).
//   - Adversarial min integer misaligned SAD across all 255 shifts mod 16 = 14,670.
//   - Min H.264 6-tap quarter-pel sync penalty across all 4,095 shifts = 5,363.
static constexpr uint8_t kSyncLatticeHost[8][16] = {
    {255,   0, 255,   0, 255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0},
    {255, 255,   0,   0, 255, 255,   0, 255, 255, 255,   0, 255,   0,   0,   0, 255},
    {  0,   0, 255, 255,   0,   0, 255,   0,   0,   0, 255,   0, 255, 255, 255, 255},
    {255,   0,   0, 255,   0, 255,   0, 255, 255, 255,   0, 255,   0, 255,   0,   0},
    {  0, 255, 255,   0, 255, 255, 255,   0,   0,   0,   0, 255, 255,   0,   0, 255},
    {255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0, 255, 255, 255,   0},
    {  0, 255,   0, 255,   0, 255, 255,   0, 255, 255,   0, 255,   0,   0,   0, 255},
    {255,   0, 255,   0,   0, 255,   0, 255,   0, 255,   0, 255,   0, 255, 255,   0},
};

__device__ __constant__ uint8_t d_sync_lattice[8][16] = {
    {255,   0, 255,   0, 255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0},
    {255, 255,   0,   0, 255, 255,   0, 255, 255, 255,   0, 255,   0,   0,   0, 255},
    {  0,   0, 255, 255,   0,   0, 255,   0,   0,   0, 255,   0, 255, 255, 255, 255},
    {255,   0,   0, 255,   0, 255,   0, 255, 255, 255,   0, 255,   0, 255,   0,   0},
    {  0, 255, 255,   0, 255, 255, 255,   0,   0,   0,   0, 255, 255,   0,   0, 255},
    {255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0, 255, 255, 255,   0},
    {  0, 255,   0, 255,   0, 255, 255,   0, 255, 255,   0, 255,   0,   0,   0, 255},
    {255,   0, 255,   0,   0, 255,   0, 255,   0, 255,   0, 255,   0, 255, 255,   0},
};

// Compact motion-vector tuple unpacked from NV_ENC_H264_MV_DATA (or fallback GPU ME).
struct MeMvEntry {
    int16_t  mvx_qpel; // relative X displacement in quarter-pel units
    int16_t  mvy_qpel; // relative Y displacement in quarter-pel units
    uint32_t mb_cost;  // SAD/SATD cost reported by NVENC
};

struct MergeStats {
    uint32_t total_checked;
    uint32_t aligned_count;
    uint32_t flagged_count;
    uint32_t merged_count;
    uint32_t rejected_kv_guard;
};

// Pack N_items FP16 Keys (indexed via slot_ids) into a 2D NV12 luma plane of size
// (grid_rows * 16) x (grid_cols * 16) with row stride `luma_pitch`.
// Launch: grid = (grid_rows * grid_cols), block = (256) (1 thread per pixel of a 16x16 MB).
__global__ void mekv_pack_keys_nv12_kernel(
    const half * __restrict__ k_bank,      // [total_slots, 128]
    const int32_t * __restrict__ slot_ids, // [n_items], or nullptr for contiguous 0..n_items-1
    int n_items,
    int grid_cols,
    float inv_head_scale_48,               // 48.0f / head_scale (calibrated excluding sinks)
    uint8_t * __restrict__ nv12_luma,
    int luma_pitch)
{
    const int mb_idx = blockIdx.x;
    const int mr = mb_idx / grid_cols;
    const int mc = mb_idx % grid_cols;
    const int tid = threadIdx.x; // 0..255 -> (r, c) inside 16x16 MB
    const int r = tid >> 4;
    const int c = tid & 15;

    uint8_t pix;
    if (r >= KEY_ROWS) {
        pix = d_sync_lattice[r - KEY_ROWS][c];
    } else if (mb_idx < n_items) {
        const int slot = slot_ids ? slot_ids[mb_idx] : mb_idx;
        const float val = __half2float(k_bank[slot * HEAD_DIM + tid]);
        const int q = __float2int_rn(static_cast<float>(KEY_Q_CENTER) + val * inv_head_scale_48);
        pix = static_cast<uint8_t>(q < KEY_Q_MIN ? KEY_Q_MIN : (q > KEY_Q_MAX ? KEY_Q_MAX : q));
    } else {
        pix = static_cast<uint8_t>(KEY_Q_CENTER);
    }

    nv12_luma[(mr * MB_SIZE + r) * luma_pitch + (mc * MB_SIZE + c)] = pix;
}

// Verify aligned NVENC ME candidates with exact FP16 (K, V) cosine similarity and merge
// verified duplicates into their matched reference slot with log(c) multiplicity update.
// Note: for concurrent duplicate hits targeting the same ref_slot within one batch, this kernel
// records winning (new_idx -> ref_slot) decisions first, or applies atomic multiplicity claim.
// Here each block handles one new_idx (128 threads = 1 thread per head_dim element).
__global__ void mekv_verify_candidates_kernel(
    const half * __restrict__ k_new,
    const half * __restrict__ v_new,
    const half * __restrict__ k_bank,
    const half * __restrict__ v_bank,
    const int32_t * __restrict__ ref_slot_ids,
    int n_new,
    int n_ref,
    int in_cols,
    int ref_cols,
    const MeMvEntry * __restrict__ mv_entries,
    uint32_t sad_thresh,
    float cos_thresh_k,
    float cos_thresh_v,
    int32_t * __restrict__ out_merge_target, // [n_new], -1 if not merged, else bank slot id
    MergeStats * __restrict__ stats)
{
    const int bi = blockIdx.x;
    if (bi >= n_new) return;
    const int tid = threadIdx.x; // 0..127

    const int mr = bi / in_cols;
    const int mc = bi % in_cols;
    const MeMvEntry mv = mv_entries[bi];

    const int abs_qx = mc * QPEL_PER_MB + static_cast<int>(mv.mvx_qpel);
    const int abs_qy = mr * QPEL_PER_MB + static_cast<int>(mv.mvy_qpel);
    const bool aligned = ((abs_qx & (QPEL_PER_MB - 1)) == 0) && ((abs_qy & (QPEL_PER_MB - 1)) == 0);

    if (tid == 0) {
        out_merge_target[bi] = -1;
        atomicAdd(&stats->total_checked, 1u);
        if (aligned) atomicAdd(&stats->aligned_count, 1u);
    }
    if (!aligned) return;

    const int ref_mc = abs_qx / QPEL_PER_MB;
    const int ref_mr = abs_qy / QPEL_PER_MB;
    if (ref_mc < 0 || ref_mr < 0 || ref_mc >= ref_cols) return;
    const int ridx = ref_mr * ref_cols + ref_mc;
    if (ridx < 0 || ridx >= n_ref || mv.mb_cost >= sad_thresh) return;

    if (tid == 0) atomicAdd(&stats->flagged_count, 1u);

    const int ref_slot = ref_slot_ids[ridx];
    const float kn = __half2float(k_new[bi * HEAD_DIM + tid]);
    const float kr = __half2float(k_bank[ref_slot * HEAD_DIM + tid]);
    const float vn = __half2float(v_new[bi * HEAD_DIM + tid]);
    const float vr = __half2float(v_bank[ref_slot * HEAD_DIM + tid]);

    __shared__ float s_dot_k[HEAD_DIM];
    __shared__ float s_nk_n[HEAD_DIM];
    __shared__ float s_nk_r[HEAD_DIM];
    __shared__ float s_dot_v[HEAD_DIM];
    __shared__ float s_nv_n[HEAD_DIM];
    __shared__ float s_nv_r[HEAD_DIM];

    s_dot_k[tid] = kn * kr;
    s_nk_n[tid]  = kn * kn;
    s_nk_r[tid]  = kr * kr;
    s_dot_v[tid] = vn * vr;
    s_nv_n[tid]  = vn * vn;
    s_nv_r[tid]  = vr * vr;
    __syncthreads();

    for (int stride = HEAD_DIM / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_dot_k[tid] += s_dot_k[tid + stride];
            s_nk_n[tid]  += s_nk_n[tid + stride];
            s_nk_r[tid]  += s_nk_r[tid + stride];
            s_dot_v[tid] += s_dot_v[tid + stride];
            s_nv_n[tid]  += s_nv_n[tid + stride];
            s_nv_r[tid]  += s_nv_r[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float cos_k = s_dot_k[0] * rsqrtf(s_nk_n[0] * s_nk_r[0] + 1e-12f);
        const float cos_v = s_dot_v[0] * rsqrtf(s_nv_n[0] * s_nv_r[0] + 1e-12f);
        if (cos_k >= cos_thresh_k && cos_v >= cos_thresh_v) {
            out_merge_target[bi] = ref_slot;
            atomicAdd(&stats->merged_count, 1u);
        } else {
            atomicAdd(&stats->rejected_kv_guard, 1u);
        }
    }
}

// Apply verified merges into (k_bank, v_bank, log_weight) without race conditions.
// Launch: grid = (1), block = (128) for small batch (B <= 64) per head, or per-head grid.
__global__ void mekv_apply_merges_kernel(
    const half * __restrict__ k_new,
    const half * __restrict__ v_new,
    const int32_t * __restrict__ merge_target,
    int n_new,
    half * __restrict__ k_bank,
    half * __restrict__ v_bank,
    float * __restrict__ slot_counts,
    half * __restrict__ log_weight)
{
    const int tid = threadIdx.x; // 0..127
    for (int bi = 0; bi < n_new; ++bi) {
        const int slot = merge_target[bi];
        if (slot < 0) continue;
        const float c = slot_counts[slot];
        const float inv = 1.0f / (c + 1.0f);
        const float kr = __half2float(k_bank[slot * HEAD_DIM + tid]);
        const float kn = __half2float(k_new[bi * HEAD_DIM + tid]);
        const float vr = __half2float(v_bank[slot * HEAD_DIM + tid]);
        const float vn = __half2float(v_new[bi * HEAD_DIM + tid]);
        k_bank[slot * HEAD_DIM + tid] = __float2half((c * kr + kn) * inv);
        v_bank[slot * HEAD_DIM + tid] = __float2half((c * vr + vn) * inv);
        __syncthreads();
        if (tid == 0) {
            const float c_next = c + 1.0f;
            slot_counts[slot] = c_next;
            log_weight[slot]  = __float2half(logf(c_next));
        }
        __syncthreads();
    }
}

// Decode-step online-softmax FlashAttention kernel with + log_weight[j] logit bias.
// One block per (layer, head) -> measures exact memory-bandwidth-bound decode attention time
// for uncompacted vs compacted KV cache (head_dim = 128, block = 128 threads = 4 warps).
__global__ void mekv_decode_attention_kernel(
    const half * __restrict__ q_all,         // [n_heads, 128]
    const half * __restrict__ k_all,         // [n_heads, kv_stride, 128]
    const half * __restrict__ v_all,         // [n_heads, kv_stride, 128]
    const half * __restrict__ log_w_all,     // [n_heads, kv_stride] (nullptr -> 0 bias)
    int kv_len,
    int kv_stride,
    float inv_sqrt_d,
    half * __restrict__ out_all)             // [n_heads, 128]
{
    const int head = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (one element of head_dim per thread)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const half * q = q_all + head * HEAD_DIM;
    const half * k_base = k_all + static_cast<size_t>(head) * kv_stride * HEAD_DIM;
    const half * v_base = v_all + static_cast<size_t>(head) * kv_stride * HEAD_DIM;
    const half * lw_base = log_w_all ? (log_w_all + static_cast<size_t>(head) * kv_stride) : nullptr;

    const float q_val = __half2float(q[tid]);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    __shared__ float warp_sums[4];

    for (int j = 0; j < kv_len; ++j) {
        const size_t off = static_cast<size_t>(j) * HEAD_DIM + tid;
        float prod = q_val * __half2float(k_base[off]);

        // Warp-level reduction (compatible with sm_61 Pascal through sm_100 Blackwell)
        for (int mask = 16; mask > 0; mask >>= 1) {
            prod += __shfl_xor_sync(0xffffffffu, prod, mask);
        }
        if (lane == 0) warp_sums[warp] = prod;
        __syncthreads();

        float dot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        float logit = dot * inv_sqrt_d + (lw_base ? __half2float(lw_base[j]) : 0.0f);

        float m_new = fmaxf(m_max, logit);
        float alpha = expf(m_max - m_new);
        float beta  = expf(logit - m_new);
        l_sum = l_sum * alpha + beta;
        acc   = acc * alpha + beta * __half2float(v_base[off]);
        m_max = m_new;
        __syncthreads();
    }

    out_all[head * HEAD_DIM + tid] = __float2half(acc / (l_sum + 1e-12f));
}

} // namespace nvenc_mekv
