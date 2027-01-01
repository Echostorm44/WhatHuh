#pragma once

#include "common.cuh"

// The speech encoders' attention, float32, with a relative position term. Rows attend only within their own run of per_block.
// One GPU block makes one row of one head.
//   score(i, j) = scale ((q_i + u) . k_j + (q_i + w) . p[center + sign (i - j)])
// where j counts from the run's first row. pos rows are pos_stride wide with head h's at h pos_head
// (pos_head 0 shares one table between the heads).
// u and w [heads][dim] may be null.
#define MAX_KEYS 2048
#define MAX_DIM 128
extern "C" __global__ void __launch_bounds__(256) speech_attention(const float* q, const float* k, const float* v, const float* u, const float* w,
    const float* pos, float* y, int rows, int per_block, int heads, int dim, int pos_stride, int pos_head, int center, int sign, float scale)
{
    __shared__ float content[MAX_DIM], place[MAX_DIM], score[MAX_KEYS], part[256];
    const int t = threadIdx.x, i = blockIdx.x, h = blockIdx.y, width = heads * dim;
    const int first = i / per_block * per_block, count = min(per_block, rows - first), inside = i - first;
    if (t < dim)
    {
        const float value = q[(long long)i * width + h * dim + t];
        content[t] = value + (u ? u[h * dim + t] : 0.0f);
        place[t] = value + (w ? w[h * dim + t] : 0.0f);
    }
    __syncthreads();
    float most = -3.4e38f;
    for (int j = t; j < count; j += 256)
    {
        const float* key = k + (long long)(first + j) * width + h * dim;
        float sum = 0.0f;
        for (int d = 0; d < dim; d++) sum += content[d] * key[d];
        const float* p = pos + (long long)(center + sign * (inside - j)) * pos_stride + h * pos_head;
        for (int d = 0; d < dim; d++) sum += place[d] * p[d];
        sum *= scale;
        score[j] = sum;
        most = fmaxf(most, sum);
    }
    part[t] = most;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (t < s) part[t] = fmaxf(part[t], part[t + s]);
        __syncthreads();
    }
    most = part[0];
    __syncthreads();
    float total = 0.0f;
    for (int j = t; j < count; j += 256)
    {
        const float e = expf(score[j] - most);
        score[j] = e;
        total += e;
    }
    part[t] = total;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (t < s) part[t] += part[t + s];
        __syncthreads();
    }
    total = part[0];
    __syncthreads();
    // Two threads a column, each over every other key.
    const int column = t & 127, half = t >> 7;
    float sum = 0.0f;
    if (column < dim)
    {
        for (int j = half; j < count; j += 2) sum += score[j] * v[(long long)(first + j) * width + h * dim + column];
    }
    part[t] = sum;
    __syncthreads();
    if (t < dim) y[(long long)i * width + h * dim + t] = (part[t] + part[t + 128]) / total;
}
