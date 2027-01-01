// What the kernels share. Values are float32 in the speech encoders and bfloat16 in the language model; kernels that take
// both are told which by a small number.
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

// Must match DTypes.KernelCode in Kernels.cs.
#define TYPE_F32 0
#define TYPE_BF16 2

// The standard -INFINITY trips a conversion warning under nvcc.
#define MINUS_INFINITY __int_as_float(0xff800000)

__device__ __forceinline__ float load_float(const void* p, long long i, int type)
{
    return type == TYPE_BF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]) : static_cast<const float*>(p)[i];
}

__device__ __forceinline__ void store_bf16(void* p, long long i, float v)
{
    static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(v);
}

__device__ __forceinline__ void store_float(void* p, long long i, int type, float v)
{
    if (type == TYPE_BF16)
    {
        store_bf16(p, i, v);
    }
    else
    {
        static_cast<float*>(p)[i] = v;
    }
}

__device__ __forceinline__ float bf16_to_float(uint16_t v)
{
    return __uint_as_float((uint32_t)v << 16);
}

__device__ __forceinline__ float round_bf16(float v)
{
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Two floats rounded to bfloat16 in one word.
__device__ __forceinline__ uint32_t pack2(float low, float high)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(low, high);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void unpack8(const uint4& raw, float (&v)[8])
{
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8])
{
    return make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7]));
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
