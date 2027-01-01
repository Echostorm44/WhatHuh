// What the kernels share. Values are float32, and large weights bfloat16 or float16: kernels are told which by a small number.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Must match DType in Kernels.cs.
#define TYPE_F32 0
#define TYPE_F16 1
#define TYPE_BF16 2

// The standard -INFINITY trips a conversion warning under nvcc.
#define MINUS_INFINITY __int_as_float(0xff800000)

__device__ __forceinline__ float load_float(const void* p, long long i, int type)
{
    return type == TYPE_BF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i])
        : type == TYPE_F16 ? __half2float(static_cast<const __half*>(p)[i])
        : static_cast<const float*>(p)[i];
}

__device__ __forceinline__ float silu(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Reductions over the whole block, which every thread gets. `scratch` holds a float per warp.
__device__ __forceinline__ float block_sum(float v, float* scratch)
{
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0)
    {
        scratch[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    return warp_sum(lane < warps ? scratch[lane] : 0.0f);
}

__device__ __forceinline__ float block_max(float v, float* scratch)
{
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0)
    {
        scratch[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    return warp_max(lane < warps ? scratch[lane] : MINUS_INFINITY);
}
