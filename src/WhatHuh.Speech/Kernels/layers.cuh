// The small layers between the multiplies and attention.
#pragma once

#include "common.cuh"

// Must match UnaryOp in Kernels.cs.
#define UNARY_COPY 0
#define UNARY_SILU 1
#define UNARY_RELU 2

// Elementwise kernels: blocks stride over the values between them.
#define FOR_EACH_VALUE(i, n) \
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

// y = op(x), converting between element types on the way.
extern "C" __global__ void unary(const void* x, int x_type, void* y, int y_type, long long n, int op)
{
    FOR_EACH_VALUE(i, n)
    {
        const float v = load_float(x, i, x_type);
        store_float(y, i, y_type, op == UNARY_SILU ? silu(v) : op == UNARY_RELU ? fmaxf(v, 0.0f) : v);
    }
}

// x *= w, in bfloat16.
extern "C" __global__ void multiply_values(uint16_t* x, const uint16_t* w, long long n)
{
    FOR_EACH_VALUE(i, n)
    {
        store_bf16(x, i, bf16_to_float(x[i]) * bf16_to_float(w[i]));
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

// The bfloat16 table's rows for some tokens.
extern "C" __global__ void embed(const uint16_t* table, const int* ids, uint16_t* y, int tokens, int width)
{
    FOR_EACH_VALUE(i, (long long)tokens * width)
    {
        const int token = (int)(i / width);
        y[i] = table[(long long)ids[token] * width + i - (long long)token * width];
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

// Each float32 row made into probabilities, in place. A block a row.
extern "C" __global__ void __launch_bounds__(256) softmax(float* x, int columns)
{
    __shared__ float scratch[8];
    float* row = x + (long long)blockIdx.x * columns;
    float best = MINUS_INFINITY;
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        best = fmaxf(best, row[c]);
    }
    best = block_max(best, scratch);
    float sum = 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        sum += expf(row[c] - best);
    }
    const float inverse = 1.0f / block_sum(sum, scratch);
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        row[c] = expf(row[c] - best) * inverse;
    }
}

// LayerNorm of each float32 row. A block a row.
extern "C" __global__ void __launch_bounds__(256) layer_norm(const float* x, const float* weight, const float* bias, float* y, int columns, float epsilon)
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
    const float inverse = rsqrtf(block_sum(squares, scratch) / columns + epsilon);
    for (int c = threadIdx.x; c < columns; c += blockDim.x)
    {
        y[base + c] = (x[base + c] - mean) * inverse * weight[c] + bias[c];
    }
}

// RMSNorm of each bfloat16 row of up to 2,048 values. A warp a row, held in registers between its two passes.
extern "C" __global__ void __launch_bounds__(256) rms_norm(const uint4* x, const uint4* weight, uint4* y, int rows, int columns, float epsilon)
{
    constexpr int HELD = 2048 / 8 / 32;
    __shared__ uint4 weights[HELD * 32];
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), pieces = columns / 8;
    const long long base = (long long)row * pieces;
    uint4 held[HELD];
#pragma unroll
    for (int i = 0; i < HELD; i++)
    {
        if (row < rows && lane + i * 32 < pieces)
        {
            held[i] = x[base + lane + i * 32];
        }
    }
    for (int c = threadIdx.x; c < pieces; c += blockDim.x)
    {
        weights[c] = weight[c];
    }
    __syncthreads();
    if (row >= rows)
    {
        return;
    }
    float squares = 0.0f, v[8], w[8];
#pragma unroll
    for (int i = 0; i < HELD; i++)
    {
        if (lane + i * 32 < pieces)
        {
            unpack8(held[i], v);
#pragma unroll
            for (int e = 0; e < 8; e++)
            {
                squares += v[e] * v[e];
            }
        }
    }
    const float inverse = rsqrtf(warp_sum(squares) / columns + epsilon);
#pragma unroll
    for (int i = 0; i < HELD; i++)
    {
        const int c = lane + i * 32;
        if (c < pieces)
        {
            unpack8(held[i], v);
            unpack8(weights[c], w);
#pragma unroll
            for (int e = 0; e < 8; e++)
            {
                v[e] = v[e] * inverse * w[e];
            }
            y[base + c] = pack8(v);
        }
    }
}

// Queries and keys made ready for attention, in place: each head of 128 RMS-normed on its own, then values i and i + 64
// turned by angles [row][64][cos, sin]. A warp a head and row; its first 16 lanes hold 8 values each.
extern "C" __global__ void __launch_bounds__(256) head_norm_rope(uint4* q, int q_heads, uint4* k, int k_heads, int rows, const uint4* q_norm, const uint4* k_norm,
    const float* angles, float epsilon)
{
    constexpr int WIDTH = 128, PIECES = WIDTH / 8;
    const int lane = threadIdx.x & 31, heads = q_heads + k_heads, item = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (item >= rows * heads)
    {
        return;
    }
    const int row = item / heads, head = item % heads;
    const bool is_q = head < q_heads, holds = lane < PIECES;
    uint4* values = is_q ? q + ((long long)row * q_heads + head) * PIECES : k + ((long long)row * k_heads + head - q_heads) * PIECES;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0}, w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (holds)
    {
        unpack8(values[lane], v);
        unpack8((is_q ? q_norm : k_norm)[lane], w);
    }
    float squares = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++)
    {
        squares += v[e] * v[e];
    }
    const float inverse = rsqrtf(warp_sum(squares) / WIDTH + epsilon);
    // Lanes 0-7 hold the first of each pair, and lane + 8 the second.
    float partner[8];
#pragma unroll
    for (int e = 0; e < 8; e++)
    {
        v[e] = round_bf16(v[e] * inverse * w[e]);
        partner[e] = __shfl_xor_sync(0xffffffffu, v[e], 8);
    }
    if (!holds)
    {
        return;
    }
#pragma unroll
    for (int e = 0; e < 8; e++)
    {
        const float* angle = angles + ((long long)row * (WIDTH / 2) + (lane & 7) * 8 + e) * 2;
        v[e] = lane < 8 ? v[e] * angle[0] - partner[e] * angle[1] : partner[e] * angle[1] + v[e] * angle[0];
    }
    values[lane] = pack8(v);
}
