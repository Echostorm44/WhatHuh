// The small layers between the multiplies and attention, all in float32.
#pragma once

#include "common.cuh"

// Must match UnaryOp in Kernels.cs.
#define UNARY_COPY 0
#define UNARY_SILU 1
#define UNARY_GELU 2

// Elementwise kernels: blocks stride over the values between them.
#define FOR_EACH_VALUE(i, n) \
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

// y = op(x).
extern "C" __global__ void unary(const float* x, float* y, long long n, int op)
{
    FOR_EACH_VALUE(i, n)
    {
        y[i] = op == UNARY_SILU ? silu(x[i]) : op == UNARY_GELU ? 0.5f * x[i] * erfcf(-0.70710678f * x[i]) : x[i];
    }
}

// y = x's left half times the sigmoid of its right half, x [rows][2 width], float32.
extern "C" __global__ void glu(const float* x, float* y, long long rows, int width)
{
    FOR_EACH_VALUE(i, rows * width)
    {
        const long long row = i / width, c = i - row * width;
        y[i] = x[row * 2 * width + c] / (1.0f + expf(-x[row * 2 * width + width + c]));
    }
}

// One filter a channel over a float32 image [height][width][channels], zeros past its edges. w is [channels][kh][kw].
extern "C" __global__ void depthwise_conv(const float* x, const float* w, const float* bias, float* y, int height, int width, int channels,
    int out_height, int out_width, int kh, int kw, int stride)
{
    FOR_EACH_VALUE(i, (long long)out_height * out_width * channels)
    {
        const int c = (int)(i % channels), pixel = (int)(i / channels);
        const int top = pixel / out_width * stride - kh / 2, left = pixel % out_width * stride - kw / 2;
        float sum = bias[c];
        for (int ky = max(0, -top); ky < kh && top + ky < height; ky++)
        {
            for (int kx = max(0, -left); kx < kw && left + kx < width; kx++)
            {
                sum += x[((long long)(top + ky) * width + left + kx) * channels + c] * w[((long long)c * kh + ky) * kw + kx];
            }
        }
        y[i] = sum;
    }
}

// y[b][c][r] = x[b][r][c] for float32 matrices, by tiles through shared memory so reads and writes are both in runs.
extern "C" __global__ void transpose(const float* x, float* y, int rows, int columns)
{
    constexpr int TILE = 32;
    __shared__ float tile[TILE][TILE + 1];
    const long long matrix = (long long)blockIdx.z * rows * columns;
    const int r0 = blockIdx.y * TILE, c0 = blockIdx.x * TILE, across = threadIdx.x;
    for (int i = threadIdx.y; i < TILE; i += blockDim.y)
    {
        if (r0 + i < rows && c0 + across < columns)
        {
            tile[i][across] = x[matrix + (long long)(r0 + i) * columns + c0 + across];
        }
    }
    __syncthreads();
    for (int i = threadIdx.y; i < TILE; i += blockDim.y)
    {
        if (r0 + across < rows && c0 + i < columns)
        {
            y[matrix + (long long)(c0 + i) * rows + r0 + across] = tile[across][i];
        }
    }
}
