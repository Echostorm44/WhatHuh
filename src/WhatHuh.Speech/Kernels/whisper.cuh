// What Whisper needs besides the multiplies and attention, all in float32.
#pragma once

#include "common.cuh"
#include "layers.cuh"

// LayerNorm of each row. A block a row.
extern "C" __global__ void __launch_bounds__(256) layer_norm(const float* x, const float* weight, const float* bias, float* y, int columns)
{
    __shared__ float scratch[8];
    const long long base = (long long)blockIdx.x * columns;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        sum += x[base + c];
    }
    const float mean = block_sum(sum, scratch) / columns;
    float squares = 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        const float d = x[base + c] - mean;
        squares += d * d;
    }
    const float inverse = rsqrtf(block_sum(squares, scratch) / columns + 1e-5f);
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        y[base + c] = (x[base + c] - mean) * inverse * weight[c] + bias[c];
    }
}

// y[i][c][tap] = x[i * stride - 1 + tap][c], zeros past the ends: what a 1D convolution 3 wide multiplies its weight by.
extern "C" __global__ void windows(const float* x, float* y, long long n, int rows, int channels, int stride)
{
    FOR_EACH_VALUE(i, n)
    {
        const long long value = i / 3, row = value / channels, from = row * stride - 1 + (i - value * 3);
        y[i] = from < 0 || from >= rows ? 0.0f : x[from * channels + value - row * channels];
    }
}

// y = a + b.
extern "C" __global__ void add(const float* a, const float* b, float* y, long long n)
{
    FOR_EACH_VALUE(i, n)
    {
        y[i] = a[i] + b[i];
    }
}

// One head's scores before the softmax, y [rows][keys], of float32 q and float16 k. A block a row.
extern "C" __global__ void __launch_bounds__(256) attention_scores(const float* q, const __half* k, float* y, int keys, int heads, int dim, int head)
{
    const int row_width = heads * dim;
    const float* query = q + (long long)blockIdx.x * row_width + head * dim;
    const float scale = rsqrtf((float)dim);
    for (int j = threadIdx.x; j < keys; j += blockDim.x)
    {
        const __half* key = k + (long long)j * row_width + head * dim;
        float sum = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            sum += query[d] * __half2float(key[d]);
        }
        y[(long long)blockIdx.x * keys + j] = sum * scale;
    }
}
