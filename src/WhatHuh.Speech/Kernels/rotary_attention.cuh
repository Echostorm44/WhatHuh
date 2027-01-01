#pragma once

#include "common.cuh"

// Cohere Transcribe's layers, in float32: RMS norm, the gated MLP's middle, and attention with each head's queries and
// keys RMS-normed and turned by their position.

#define MOST_HEAD_WIDTH 160
#define MOST_ATTENDED 4096

// RMSNorm of each row. A block a row.
extern "C" __global__ void __launch_bounds__(256) rms_norm_float(const float* x, const float* weight, float* y, int columns, float epsilon)
{
    __shared__ float scratch[8];
    const long long base = (long long)blockIdx.x * columns;
    float squares = 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        squares += x[base + c] * x[base + c];
    }
    const float inverse = rsqrtf(block_sum(squares, scratch) / columns + epsilon);
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        y[base + c] = x[base + c] * inverse * weight[c];
    }
}

// Four values of a large weight at once.
__device__ __forceinline__ float4 load_four(const void* p, long long i, int type)
{
    if (type == TYPE_F32)
    {
        return static_cast<const float4*>(p)[i];
    }
    const uint2 bits = static_cast<const uint2*>(p)[i];
    const float2 a = type == TYPE_F16 ? __half22float2(*reinterpret_cast<const __half2*>(&bits.x)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
    const float2 b = type == TYPE_F16 ? __half22float2(*reinterpret_cast<const __half2*>(&bits.y)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// The same as multiply_float for a few rows of x, where a tile would spend its time waiting: a warp makes one value of y.
// There's a multiple of four inputs.
extern "C" __global__ void __launch_bounds__(256) multiply_few(const float* x, const void* weight, const float* bias, const float* residual, float* y,
    int inputs, int outputs, float alpha, int type)
{
    const int lane = threadIdx.x & 31, fours = inputs / 4;
    const long long column = (long long)blockIdx.x * 8 + (threadIdx.x >> 5), i = blockIdx.y * (long long)outputs + column;
    if (column >= outputs)
    {
        return;
    }
    const float4* row = reinterpret_cast<const float4*>(x + blockIdx.y * (long long)inputs);
    const long long base = column * fours;
    float sum = 0.0f;
    for (int k = lane; k < fours; k += 32)
    {
        const float4 a = row[k], b = load_four(weight, base + k, type);
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    sum = warp_sum(sum);
    if (lane == 0)
    {
        y[i] = alpha * sum + (bias ? bias[column] : 0.0f) + (residual ? residual[i] : 0.0f);
    }
}

// y[i][c] = x[i][from[c]], of things `width` wide.
extern "C" __global__ void pick_columns(const float* x, const int* from, float* y, int rows, int columns, int width)
{
    const long long n = (long long)rows * columns * width;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    {
        const long long thing = i / width, row = thing / columns;
        y[i] = x[(row * columns + from[thing - row * columns]) * width + i - thing * width];
    }
}

// gate = silu(gate) * up
extern "C" __global__ void gate_float(float* gate, const float* up, long long n)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    {
        gate[i] = silu(gate[i]) * up[i];
    }
}

// Each head of each row, x [rows][heads][dim], RMS-normed and then turned by its row's angles, [row][dim / 2 cosines, dim / 2
// sines], in place. The first half of a head pairs with the second. No angles, no turn. A warp a head.
extern "C" __global__ void __launch_bounds__(256) norm_and_turn(float* x, int total, int heads, int dim, const float* weight, const float* angles, float epsilon)
{
    const int lane = threadIdx.x & 31, half = dim / 2;
    for (long long head = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); head < total; head += (long long)gridDim.x * 8)
    {
        float* values = x + head * dim;
        float squares = 0.0f;
        for (int d = lane; d < dim; d += 32)
        {
            squares += values[d] * values[d];
        }
        const float inverse = rsqrtf(warp_sum(squares) / dim + epsilon);
        const float* turn = angles ? angles + head / heads * dim : nullptr;
        for (int d = lane; d < half; d += 32)
        {
            const float a = values[d] * inverse * weight[d], b = values[half + d] * inverse * weight[half + d];
            const float cosine = turn ? turn[d] : 1.0f, sine = turn ? turn[half + d] : 0.0f;
            values[d] = a * cosine - b * sine;
            values[half + d] = b * cosine + a * sine;
        }
    }
}

// Each row of q attends to the first `keys` rows of k and v. Several query heads may share a key head. A block makes one row
// of one head.
//
// A causal q holds several texts side by side, [token][text], and so do k and v: a token attends to its own text, up to
// itself, with `first` tokens before the first one here.
extern "C" __global__ void __launch_bounds__(256) attend_float(const float* q, const float* k, const float* v, float* y, int keys, int heads, int key_heads,
    int dim, int texts, int first)
{
    __shared__ float query[MOST_HEAD_WIDTH], score[MOST_ATTENDED], scratch[8];
    const int t = threadIdx.x, i = blockIdx.x, h = blockIdx.y, kh = h / (heads / key_heads);
    const int count = texts ? first + i / texts + 1 : keys;
    const long long row = (long long)i * heads * dim + h * dim, key_width = (long long)key_heads * dim * max(texts, 1);
    const long long own = (texts ? (long long)(i % texts) * key_heads : 0) * dim + kh * dim;
    if (t < dim)
    {
        query[t] = q[row + t];
    }
    __syncthreads();
    const float scale = rsqrtf((float)dim);
    float most = MINUS_INFINITY;
    for (int j = t; j < count; j += 256)
    {
        const float* key = k + j * key_width + own;
        float sum = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            sum += query[d] * key[d];
        }
        score[j] = sum * scale;
        most = fmaxf(most, score[j]);
    }
    most = block_max(most, scratch);
    float total = 0.0f;
    for (int j = t; j < count; j += 256)
    {
        score[j] = expf(score[j] - most);
        total += score[j];
    }
    total = block_sum(total, scratch);
    __syncthreads();
    if (t < dim)
    {
        float sum = 0.0f;
        for (int j = 0; j < count; j++)
        {
            sum += score[j] * v[j * key_width + own + t];
        }
        y[row + t] = sum / total;
    }
}
