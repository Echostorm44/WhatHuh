// C = alpha A Bᵀ + bias + residual in float32, for A [m][k] and B [n][k], and a 3 x 3 convolution with stride 2 done the same
// way, its A being each output pixel's window of the input, gathered as it's read.
//
// A block makes a 64 x 64 tile of C, 16 of K at a time through shared memory, a 4 x 4 piece of it a thread.
#pragma once

#include "common.cuh"

// Must match FloatArgs in Kernels.cs.
struct FloatArgs
{
    const float* a;
    const void* b;
    float* c;
    const float* bias;       // [n], or null
    const float* residual;   // laid out like C, or null; may be C itself
    int m, n, k;
    float alpha;
    int first_tile;          // the first row of tiles this launch covers, for more than one grid takes
    int height, width, channels, out_width;   // convolution: the input image, and the output's width
    int packed;              // b is bfloat16
};

namespace float_tiles
{
constexpr int TILE = 64;
constexpr int BK = 16;
constexpr int THREADS = 256;
constexpr int WINDOW = 3, STRIDE = 2, PAD = 1;

// Column k of the window at output pixel `row`: [3][3][channels], zeros past the image's edges.
__device__ __forceinline__ float gather(const FloatArgs& g, int row, int k)
{
    const int tap = k / g.channels, channel = k - tap * g.channels;
    const int y = row / g.out_width * STRIDE - PAD + tap / WINDOW, x = row % g.out_width * STRIDE - PAD + tap % WINDOW;
    return y < 0 || x < 0 || y >= g.height || x >= g.width ? 0.0f : g.a[((long long)y * g.width + x) * g.channels + channel];
}

template <bool CONV>
__device__ __forceinline__ void run(const FloatArgs& g)
{
    __shared__ float sa[BK][TILE + 4];
    __shared__ float sb[BK][TILE + 4];
    const int M = g.m, N = g.n, K = g.k;
    const int block_row = (blockIdx.y + g.first_tile) * TILE, block_col = blockIdx.x * TILE;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
    {
        acc[i >> 2][i & 3] = 0.0f;
    }
    for (int k0 = 0; k0 < K; k0 += BK)
    {
        const int k = k0 + tx;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int r = ty + 16 * i, row = block_row + r, column = block_col + r;
            sa[tx][r] = row >= M || k >= K ? 0.0f : CONV ? gather(g, row, k) : g.a[(long long)row * K + k];
            sb[tx][r] = column >= N || k >= K ? 0.0f : load_float(g.b, (long long)column * K + k, g.packed ? TYPE_BF16 : TYPE_F32);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk++)
        {
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    acc[i][j] = fmaf(sa[kk][ty * 4 + i], sb[kk][tx * 4 + j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; i++)
    {
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int row = block_row + ty * 4 + i, col = block_col + tx * 4 + j;
            if (row < M && col < N)
            {
                const long long at = (long long)row * N + col;
                float v = acc[i][j] * g.alpha;
                v += g.bias != nullptr ? g.bias[col] : 0.0f;
                v += g.residual != nullptr ? g.residual[at] : 0.0f;
                g.c[at] = v;
            }
        }
    }
}
} // namespace float_tiles

extern "C" __global__ void __launch_bounds__(float_tiles::THREADS) multiply_float(const FloatArgs g) { float_tiles::run<false>(g); }
extern "C" __global__ void __launch_bounds__(float_tiles::THREADS) halve(const FloatArgs g) { float_tiles::run<true>(g); }
