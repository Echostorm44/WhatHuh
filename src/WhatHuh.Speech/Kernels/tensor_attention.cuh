// Attention over what was heard, on the tensor cores: softmax(Q Kᵀ / 8) V for heads 64 wide, without ever writing the scores to
// memory. float16 in, float32 sums and output.
//
// Each block takes 64 queries of one head, and each of its four warps owns 16 of them. Keys and values stream through shared memory
// 64 at a time. Scores live only in registers: the running softmax is kept for each row, and the output rescaled whenever a row's
// maximum grows.
//
// mma.sync is used directly because its register layout is documented. Each thread knows which rows and columns of a tile it holds,
// so the softmax works on the sums in place, and the probabilities are the next multiply's input without touching shared memory.
#pragma once

#include "common.cuh"

namespace tensor
{
constexpr int D = 64, KEYS = 64, ROWS = 64, THREADS = 128;
constexpr int D_TILES = D / 8, K_CHUNKS = D / 16, S_TILES = KEYS / 8, ROW_CHUNKS = D / 8;

__device__ __forceinline__ uint32_t shared_address(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 bytes from global to shared memory. If not valid, zeros, and nothing is read.
__device__ __forceinline__ void copy16(void* destination, const void* source, bool valid)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_address(destination)), "l"(source), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void wait()
{
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void load(uint32_t (&r)[4], const void* p)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}

__device__ __forceinline__ void load_transposed(uint32_t (&r)[4], const void* p)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}

// D (16 x 8, float) += A (16 x 16, by rows) B (16 x 8, by columns).
__device__ __forceinline__ void multiply(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack(float low, float high)
{
    __half2 v = __floats2half2_rn(low, high);
    return *reinterpret_cast<uint32_t*>(&v);
}

// Over the four threads that share a row.
__device__ __forceinline__ float row_max(float v)
{
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float row_sum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
} // namespace tensor

// q [rows][heads][64], k and v [keys][heads][64], y as q.
extern "C" __global__ void __launch_bounds__(tensor::THREADS) attend_heard(const uint16_t* q, const uint16_t* k, const uint16_t* v, float* y,
    int rows, int keys, int heads)
{
    using namespace tensor;
    // Two stages of keys and values, [key][d], with piece c of row r kept at c ^ (r & 7) so that the copies in and the loads out
    // never fight over a bank. The values are transposed as they're loaded.
    __shared__ __align__(128) uint16_t ks[2][KEYS * D];
    __shared__ __align__(128) uint16_t vs[2][KEYS * D];
    auto at = [](int row, int piece) { return row * D + ((piece ^ (row & 7)) << 3); };

    const int thread = threadIdx.x, lane = thread & 31, group = lane >> 2, quad = lane & 3;
    const long long stride = (long long)heads * D;
    const int column = blockIdx.y * D, row_a = blockIdx.x * ROWS + (thread >> 5) * 16 + group, row_b = row_a + 8;

    // This warp's queries, as the multiply wants them, stay in registers.
    uint32_t query[K_CHUNKS][4];
    auto load_query = [&](int row, int d) { return row < rows ? *reinterpret_cast<const uint32_t*>(q + row * stride + column + d) : 0u; };
#pragma unroll
    for (int c = 0; c < K_CHUNKS; c++)
    {
        const int d = c * 16 + quad * 2;
        query[c][0] = load_query(row_a, d);
        query[c][1] = load_query(row_b, d);
        query[c][2] = load_query(row_a, d + 8);
        query[c][3] = load_query(row_b, d + 8);
    }

    float out[D_TILES][4];
#pragma unroll
    for (int t = 0; t < D_TILES * 4; t++)
    {
        out[t >> 2][t & 3] = 0.0f;
    }
    float max_a = MINUS_INFINITY, max_b = MINUS_INFINITY, sum_a = 0.0f, sum_b = 0.0f;

    const int tiles = (keys + KEYS - 1) / KEYS;
    auto fetch = [&](int stage, int first)
    {
        for (int i = thread; i < KEYS * ROW_CHUNKS; i += THREADS)
        {
            const int key = i / ROW_CHUNKS, piece = i % ROW_CHUNKS;
            const bool valid = first + key < keys;
            const long long from = (valid ? first + key : 0) * stride + column + piece * 8;
            copy16(&ks[stage][at(key, piece)], k + from, valid);
            copy16(&vs[stage][at(key, piece)], v + from, valid);
        }
    };
    fetch(0, 0);
    commit();

    for (int tile = 0; tile < tiles; tile++)
    {
        // These keys are in, and every warp is done with the last ones, so the next are fetched over them while these are used.
        const int first = tile * KEYS, stage = tile & 1;
        wait();
        __syncthreads();
        if (tile + 1 < tiles)
        {
            fetch(stage ^ 1, first + KEYS);
        }
        commit();

        float s[S_TILES][4];
#pragma unroll
        for (int t = 0; t < S_TILES * 4; t++)
        {
            s[t >> 2][t & 3] = 0.0f;
        }
#pragma unroll
        for (int p = 0; p < S_TILES / 2; p++)
        {
#pragma unroll
            for (int c = 0; c < K_CHUNKS; c++)
            {
                uint32_t r[4];
                load(r, &ks[stage][at(p * 16 + (lane & 7) + ((lane >> 4) << 3), 2 * c + ((lane >> 3) & 1))]);
                multiply(s[2 * p], query[c], r[0], r[1]);
                multiply(s[2 * p + 1], query[c], r[2], r[3]);
            }
        }

        // Each thread holds parts of two rows, a and b. 2^x stands in for e^x.
        constexpr float SCALE = 0.125f * 1.4426950408889634f;
        float new_a = max_a, new_b = max_b;
#pragma unroll
        for (int t = 0; t < S_TILES; t++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                s[t][e] = first + t * 8 + quad * 2 + (e & 1) < keys ? s[t][e] * SCALE : MINUS_INFINITY;
            }
            new_a = fmaxf(new_a, fmaxf(s[t][0], s[t][1]));
            new_b = fmaxf(new_b, fmaxf(s[t][2], s[t][3]));
        }
        new_a = row_max(new_a);
        new_b = row_max(new_b);
        const float rescale_a = exp2f(max_a - new_a), rescale_b = exp2f(max_b - new_b);
        max_a = new_a;
        max_b = new_b;
        sum_a *= rescale_a;
        sum_b *= rescale_b;
#pragma unroll
        for (int t = 0; t < S_TILES; t++)
        {
            s[t][0] = exp2f(s[t][0] - max_a);
            s[t][1] = exp2f(s[t][1] - max_a);
            s[t][2] = exp2f(s[t][2] - max_b);
            s[t][3] = exp2f(s[t][3] - max_b);
            sum_a += s[t][0] + s[t][1];
            sum_b += s[t][2] + s[t][3];
        }
#pragma unroll
        for (int t = 0; t < D_TILES; t++)
        {
            out[t][0] *= rescale_a;
            out[t][1] *= rescale_a;
            out[t][2] *= rescale_b;
            out[t][3] *= rescale_b;
        }

        // The scores lie just as the left side of this multiply does.
#pragma unroll
        for (int c = 0; c < KEYS / 16; c++)
        {
            const uint32_t p[4] = {pack(s[2 * c][0], s[2 * c][1]), pack(s[2 * c][2], s[2 * c][3]), pack(s[2 * c + 1][0], s[2 * c + 1][1]),
                pack(s[2 * c + 1][2], s[2 * c + 1][3])};
#pragma unroll
            for (int o = 0; o < D_TILES / 2; o++)
            {
                uint32_t r[4];
                load_transposed(r, &vs[stage][at(c * 16 + (lane & 15), 2 * o + (lane >> 4))]);
                multiply(out[2 * o], p, r[0], r[1]);
                multiply(out[2 * o + 1], p, r[2], r[3]);
            }
        }
    }

    const float inverse_a = 1.0f / row_sum(sum_a), inverse_b = 1.0f / row_sum(sum_b);
#pragma unroll
    for (int t = 0; t < D_TILES; t++)
    {
        const int d = column + t * 8 + quad * 2;
        if (row_a < rows)
        {
            *reinterpret_cast<float2*>(y + row_a * stride + d) = make_float2(out[t][0] * inverse_a, out[t][1] * inverse_a);
        }
        if (row_b < rows)
        {
            *reinterpret_cast<float2*>(y + row_b * stride + d) = make_float2(out[t][2] * inverse_b, out[t][3] * inverse_b);
        }
    }
}

// y = x, as float16.
extern "C" __global__ void narrow(const float* x, __half* y, long long n)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    {
        y[i] = __float2half_rn(x[i]);
    }
}
