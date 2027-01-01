// One bfloat16 row times weights [n][k]: a language model making one token. Reading the weights is all the work there is, so
// it's laid out for the memory bus: each weight row is streamed in 16-byte pieces by `split` warps of a block, which share K
// between them, and the rest of the block's warps take the next columns. x is small and read through the L1 cache. Up to
// three weights that read the same x run as one launch, the columns of each after the last's.
#pragma once

#include "common.cuh"

namespace row
{
constexpr int WARPS = 8;

// Must match RowArgs in Kernels.cs.
struct Part
{
    const uint16_t* weight;
    uint16_t* y;
    long long n;
};

struct Args
{
    Part parts[3];
    const uint16_t* x;
    const uint16_t* residual;   // added to y, or null; may be y itself
    int k;
    int count;
    int split;
};

// This lane's share of one weight row times x.
__device__ __forceinline__ float accumulate(const Args& g, const uint16_t* weight, int column, int part)
{
    const uint4* w = reinterpret_cast<const uint4*>(weight + (long long)column * g.k);
    const uint4* x = reinterpret_cast<const uint4*>(g.x);
    const int pieces = g.k >> 3;
    float sum = 0.0f;
#pragma unroll 4
    for (int p = part * 32 + (threadIdx.x & 31); p < pieces; p += 32 * g.split)
    {
        const uint4 wp = __ldcs(w + p), xp = __ldg(x + p);
        const uint16_t* wv = reinterpret_cast<const uint16_t*>(&wp);
        const uint16_t* xv = reinterpret_cast<const uint16_t*>(&xp);
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
            sum = fmaf(bf16_to_float(wv[j]), bf16_to_float(xv[j]), sum);
        }
    }
    return sum;
}

// The lanes' sums, then the column's warps' in order. Only its first warp gets the answer.
__device__ __forceinline__ float combine(float sum, float* partial, int split)
{
    const int warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (split == 1)
    {
        return sum;
    }
    if ((threadIdx.x & 31) == 0)
    {
        partial[warp] = sum;
    }
    __syncthreads();
    sum = partial[warp];
    for (int other = warp + 1; other < warp + split && other < WARPS; other++)
    {
        sum += partial[other];
    }
    return sum;
}
} // namespace row

extern "C" __global__ void __launch_bounds__(row::WARPS * 32) multiply_row(const row::Args g)
{
    __shared__ float partial[row::WARPS];
    const int warp = threadIdx.x >> 5, part = warp % g.split;
    int column = blockIdx.x * (row::WARPS / g.split) + warp / g.split, which = 0;
    while (which + 1 < g.count && column >= g.parts[which].n)
    {
        column -= (int)g.parts[which++].n;
    }
    const row::Part own = g.parts[which];
    const bool inside = column < own.n;
    const float sum = row::combine(inside ? row::accumulate(g, own.weight, column, part) : 0.0f, partial, g.split);
    if (inside && part == 0 && (threadIdx.x & 31) == 0)
    {
        store_bf16(own.y, column, g.residual != nullptr ? sum + bf16_to_float(g.residual[column]) : sum);
    }
}

// y = silu(x gateᵀ) · (x upᵀ), rounded after each step as the separate kernels round.
extern "C" __global__ void __launch_bounds__(row::WARPS * 32) multiply_row_gated(const row::Args g)
{
    __shared__ float gates[row::WARPS], ups[row::WARPS];
    const int warp = threadIdx.x >> 5, part = warp % g.split;
    const int column = blockIdx.x * (row::WARPS / g.split) + warp / g.split;
    const bool inside = column < g.parts[0].n;
    const float gate = row::combine(inside ? row::accumulate(g, g.parts[0].weight, column, part) : 0.0f, gates, g.split);
    const float up = row::combine(inside ? row::accumulate(g, g.parts[1].weight, column, part) : 0.0f, ups, g.split);
    if (inside && part == 0 && (threadIdx.x & 31) == 0)
    {
        store_bf16(g.parts[0].y, column, round_bf16(silu(round_bf16(gate))) * round_bf16(up));
    }
}

// The likeliest token by its logits, the first on a tie, written to ids[step] and to pinned memory the CPU reads.
extern "C" __global__ void __launch_bounds__(1024) pick_token(const uint16_t* logits, int vocabulary, int* ids, int step, volatile int* host)
{
    __shared__ float values[32];
    __shared__ int places[32];
    float best = MINUS_INFINITY;
    int at = 0x7fffffff;
    for (int v = threadIdx.x; v < vocabulary; v += blockDim.x)
    {
        const float s = bf16_to_float(logits[v]);
        if (s > best)
        {
            best = s;
            at = v;
        }
    }
    auto reduce = [&]()
    {
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            const float other = __shfl_xor_sync(0xffffffffu, best, offset);
            const int other_at = __shfl_xor_sync(0xffffffffu, at, offset);
            if (other > best || (other == best && other_at < at))
            {
                best = other;
                at = other_at;
            }
        }
    };
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    reduce();
    if (lane == 0)
    {
        values[warp] = best;
        places[warp] = at;
    }
    __syncthreads();
    if (warp == 0)
    {
        best = values[lane];
        at = places[lane];
        reduce();
        if (lane == 0)
        {
            ids[step] = at;
            *host = at;
        }
    }
}
