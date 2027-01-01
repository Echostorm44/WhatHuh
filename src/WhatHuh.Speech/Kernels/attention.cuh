// The language model's attention, softmax(Q Kᵀ scale) V in bfloat16 with float sums, heads 128 wide: a prompt over itself, and
// one new token over the cache. Each key head serves `group` query heads. q is [rows][heads][128], and k and v
// [rows][key heads][128].
#pragma once

#include "tensor_cores.cuh"

// A causal prompt. A block takes 64 queries of one head, each of its four warps 16 of them, and keys and values stream through
// shared memory 32 at a time. Scores live only in registers: the softmax is kept running per row, and the output is rescaled
// whenever a row's maximum grows. The tensor cores' register layout is documented, so the softmax works on the scores in
// place and they become the next multiply's input.
namespace prompt
{
constexpr int D = 128;
constexpr int BR = 64;        // queries a block
constexpr int BC = 32;        // keys a step
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;

// Must match PromptArgs in Kernels.cs.
struct Args
{
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* y;
    int rows;
    int width, key_width;     // values in a row of q and y, and of k and v
    int group;
    float scale_log2;         // the scale times log2(e), so exp2 can replace exp
};

__device__ __forceinline__ void run(const Args& g)
{
    constexpr int D_TILES = D / 8;      // 8-column tiles of the output
    constexpr int K_CHUNKS = D / 16;    // 16-wide pieces of Q Kᵀ's inner dimension
    constexpr int S_TILES = BC / 8;     // 8-column tiles of the scores
    constexpr int ROW_CHUNKS = D / 8;   // 16-byte pieces of a key

    // Two stages of keys and values, both [key][d] and swizzled (chunk c of row r at c ^ (r & 7)) so cp.async writes
    // and ldmatrix reads are conflict-free. Values are read transposed by ldmatrix.trans, never rearranged.
    __shared__ __align__(128) uint16_t ks[2][BC * D];
    __shared__ __align__(128) uint16_t vs[2][BC * D];
    auto at = [](int row, int chunk) { return row * D + ((chunk ^ (row & 7)) << 3); };

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;        // row within the warp's 16 (and +8)
    const int quad = lane & 3;          // which pair of columns
    const int head = blockIdx.y;

    const uint16_t* Q = g.q + head * D;
    const uint16_t* K = g.k + head / g.group * D;
    const uint16_t* V = g.v + head / g.group * D;

    const int q0 = blockIdx.x * BR + warp * 16;
    const int row_a = q0 + group;
    const int row_b = row_a + 8;

    // This warp's 16 queries as mma A fragments, held in registers for the whole loop.
    uint32_t qf[K_CHUNKS][4];
#pragma unroll
    for (int c = 0; c < K_CHUNKS; c++)
    {
        const int col = c * 16 + quad * 2;
        auto load2 = [&](int row, int at) -> uint32_t
        {
            return row < g.rows ? *reinterpret_cast<const uint32_t*>(Q + (long long)row * g.width + at) : 0u;
        };
        qf[c][0] = load2(row_a, col);
        qf[c][1] = load2(row_b, col);
        qf[c][2] = load2(row_a, col + 8);
        qf[c][3] = load2(row_b, col + 8);
    }

    float out[D_TILES][4];
#pragma unroll
    for (int t = 0; t < D_TILES; t++)
    {
        out[t][0] = out[t][1] = out[t][2] = out[t][3] = 0.0f;
    }
    float max_a = MINUS_INFINITY, max_b = MINUS_INFINITY;
    float sum_a = 0.0f, sum_b = 0.0f;

    const int key_end = min(g.rows, (int)blockIdx.x * BR + BR);
    const int tiles = (key_end + BC - 1) / BC;
    auto load_kv = [&](int stage, int k0)
    {
        for (int chunk = tid; chunk < BC * ROW_CHUNKS; chunk += THREADS)
        {
            const int key = chunk / ROW_CHUNKS;
            const int c = chunk % ROW_CHUNKS;
            const bool valid = k0 + key < g.rows;
            const long long row = valid ? (long long)(k0 + key) : 0;
            copy16(shared_address(&ks[stage][at(key, c)]), K + row * g.key_width + c * 8, valid);
            copy16(shared_address(&vs[stage][at(key, c)]), V + row * g.key_width + c * 8, valid);
        }
    };
    load_kv(0, 0);
    commit();

    for (int tile = 0; tile < tiles; tile++)
    {
        const int k0 = tile * BC;
        const int stage = tile & 1;
        // This block's keys and values are in, and every warp is done with the last block's, so the other stage is
        // free: fetch the next keys and values into it while this block is worked on.
        wait<0>();
        __syncthreads();
        if (tile + 1 < tiles)
        {
            load_kv(stage ^ 1, k0 + BC);
        }
        commit();

        // Scores for this warp's 16 queries against these keys. One ldmatrix gives two 8-key tiles over 16 dims.
        float s[S_TILES][4];
#pragma unroll
        for (int t = 0; t < S_TILES; t++)
        {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
        }
#pragma unroll
        for (int p = 0; p < S_TILES / 2; p++)
        {
#pragma unroll
            for (int c = 0; c < K_CHUNKS; c++)
            {
                const int key = p * 16 + (lane & 7) + ((lane >> 4) << 3);
                uint32_t r[4];
                ldmatrix4(r, shared_address(&ks[stage][at(key, 2 * c + ((lane >> 3) & 1))]));
                mma(s[2 * p], qf[c], r[0], r[1]);
                mma(s[2 * p + 1], qf[c], r[2], r[3]);
            }
        }

        // Online softmax over this block of keys, two rows per thread (row_a and row_b).
        float new_a = max_a, new_b = max_b;
#pragma unroll
        for (int t = 0; t < S_TILES; t++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                const int key = k0 + t * 8 + quad * 2 + (e & 1);
                const int row = e < 2 ? row_a : row_b;
                const bool masked = key >= g.rows || key > row;
                s[t][e] = masked ? MINUS_INFINITY : s[t][e] * g.scale_log2;
            }
            new_a = fmaxf(new_a, fmaxf(s[t][0], s[t][1]));
            new_b = fmaxf(new_b, fmaxf(s[t][2], s[t][3]));
        }
        // The four threads sharing a row hold its columns between them.
        new_a = fmaxf(new_a, __shfl_xor_sync(0xffffffffu, new_a, 1));
        new_a = fmaxf(new_a, __shfl_xor_sync(0xffffffffu, new_a, 2));
        new_b = fmaxf(new_b, __shfl_xor_sync(0xffffffffu, new_b, 1));
        new_b = fmaxf(new_b, __shfl_xor_sync(0xffffffffu, new_b, 2));
        // A fully masked row so far keeps a maximum of -inf; subtracting 0 instead keeps exp2 at 0, not NaN.
        const float base_a = new_a == MINUS_INFINITY ? 0.0f : new_a;
        const float base_b = new_b == MINUS_INFINITY ? 0.0f : new_b;
        const float rescale_a = exp2f(max_a - base_a);
        const float rescale_b = exp2f(max_b - base_b);
        max_a = new_a;
        max_b = new_b;

        float part_a = 0.0f, part_b = 0.0f;
#pragma unroll
        for (int t = 0; t < S_TILES; t++)
        {
            s[t][0] = exp2f(s[t][0] - base_a);
            s[t][1] = exp2f(s[t][1] - base_a);
            s[t][2] = exp2f(s[t][2] - base_b);
            s[t][3] = exp2f(s[t][3] - base_b);
            part_a += s[t][0] + s[t][1];
            part_b += s[t][2] + s[t][3];
        }
        sum_a = sum_a * rescale_a + part_a;
        sum_b = sum_b * rescale_b + part_b;
#pragma unroll
        for (int t = 0; t < D_TILES; t++)
        {
            out[t][0] *= rescale_a;
            out[t][1] *= rescale_a;
            out[t][2] *= rescale_b;
            out[t][3] *= rescale_b;
        }

        // out += P V. The score accumulators are already laid out as the A fragments of this multiply.
#pragma unroll
        for (int c = 0; c < BC / 16; c++)
        {
            uint32_t p[4] = {
                pack2(s[2 * c][0], s[2 * c][1]),
                pack2(s[2 * c][2], s[2 * c][3]),
                pack2(s[2 * c + 1][0], s[2 * c + 1][1]),
                pack2(s[2 * c + 1][2], s[2 * c + 1][3]),
            };
            // ldmatrix.trans turns 16 keys x 16 dims of V ([key][d] in shared memory) into B fragments for two
            // 8-dim output tiles.
#pragma unroll
            for (int q = 0; q < D_TILES / 2; q++)
            {
                const int key = c * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                uint32_t r[4];
                ldmatrix4_trans(r, shared_address(&vs[stage][at(key, 2 * q + (lane >> 4))]));
                mma(out[2 * q], p, r[0], r[1]);
                mma(out[2 * q + 1], p, r[2], r[3]);
            }
        }
    }

    // Each row's sum is spread over its four threads too.
    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 1);
    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 2);
    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 1);
    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 2);
    const float inv_a = sum_a > 0.0f ? 1.0f / sum_a : 0.0f;
    const float inv_b = sum_b > 0.0f ? 1.0f / sum_b : 0.0f;

    // Each warp's 16 rows go out through shared memory (the keys' first stage, free once every warp is past the last keys),
    // swizzled like the keys, so they leave as whole 16-byte pieces of a row.
    static_assert(WARPS * 16 * D <= 2 * BC * D, "the warps' rows must fit in the key stages");
    __syncthreads();
    uint16_t* staged = &ks[0][0] + warp * 16 * D;
#pragma unroll
    for (int t = 0; t < D_TILES; t++)
    {
        *reinterpret_cast<uint32_t*>(&staged[at(group, t) + quad * 2]) = pack2(out[t][0] * inv_a, out[t][1] * inv_a);
        *reinterpret_cast<uint32_t*>(&staged[at(group + 8, t) + quad * 2]) = pack2(out[t][2] * inv_b, out[t][3] * inv_b);
    }
    __syncwarp();
    uint16_t* O = g.y + head * D;
#pragma unroll
    for (int i = lane; i < 16 * ROW_CHUNKS; i += 32)
    {
        const int r = i / ROW_CHUNKS;
        const int c = i % ROW_CHUNKS;
        if (q0 + r < g.rows)
        {
            store16(O + (long long)(q0 + r) * g.width + c * 8, *reinterpret_cast<const uint4*>(&staged[at(r, c)]));
        }
    }
}
} // namespace prompt

extern "C" __global__ void __launch_bounds__(prompt::THREADS) attention(const prompt::Args g)
{
    prompt::run(g);
}

// One new token. The prompt kernel's tiles of queries would leave nearly all of the GPU idle, so the keys are split into chunks,
// a block for each key head and chunk, which holds every query head that shares the key head. It keeps a running maximum, sum
// and weighted values per query head, and attention_row_combine weighs the chunks together by their maxima.
namespace decode
{
constexpr int D = 128;
constexpr int WARPS = 4;
constexpr int MAX_GROUP = 8;     // query heads a key head
constexpr int AHEAD = 4;         // keys a warp loads at once
constexpr int MAX_CHUNKS = 256;  // blocks of keys a head

// Must match RowAttentionArgs in Kernels.cs.
struct Args
{
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    float* partial;              // [heads][chunks][D + 2]: weighted values, then the chunk's maximum and sum
    int keys;
    int chunk;                   // keys a block
    int group;
    float scale_log2;
};

__device__ __forceinline__ void load_values(const uint16_t* base, long long at, float (&f)[D / 32])
{
    const uint2 packed = *reinterpret_cast<const uint2*>(base + at);
    const uint16_t* v = reinterpret_cast<const uint16_t*>(&packed);
#pragma unroll
    for (int j = 0; j < D / 32; j++)
    {
        f[j] = bf16_to_float(v[j]);
    }
}

__device__ __forceinline__ void chunk(const Args& a)
{
    constexpr int PER = D / 32;    // values of a head per lane
    __shared__ float shared[WARPS][MAX_GROUP][D + 2];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kv_head = blockIdx.x, piece = blockIdx.y, chunks = gridDim.y;
    const int start = piece * a.chunk, end = min(a.keys, start + a.chunk);

    float q[MAX_GROUP][PER], acc[MAX_GROUP][PER], best[MAX_GROUP], sum[MAX_GROUP];
#pragma unroll
    for (int g = 0; g < MAX_GROUP; g++)
    {
        if (g < a.group)
        {
            load_values(a.q, (long long)(kv_head * a.group + g) * D + lane * PER, q[g]);
        }
#pragma unroll
        for (int d = 0; d < PER; d++)
        {
            q[g][d] = g < a.group ? q[g][d] * a.scale_log2 : 0.0f;
            acc[g][d] = 0.0f;
        }
        best[g] = MINUS_INFINITY;
        sum[g] = 0.0f;
    }

    // Each warp takes every WARPS-th key, AHEAD of them loaded before any is used, so their loads are in flight together.
    for (int base = start + warp; base < end; base += WARPS * AHEAD)
    {
        float kf[AHEAD][PER], vf[AHEAD][PER];
#pragma unroll
        for (int u = 0; u < AHEAD; u++)
        {
            const int j = base + u * WARPS;
            if (j < end)
            {
                load_values(a.k, ((long long)j * gridDim.x + kv_head) * D + lane * PER, kf[u]);
                load_values(a.v, ((long long)j * gridDim.x + kv_head) * D + lane * PER, vf[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < AHEAD; u++)
        {
            if (base + u * WARPS >= end)
            {
                break;
            }
#pragma unroll
            for (int g = 0; g < MAX_GROUP; g++)
            {
                if (g < a.group)
                {
                    float s = 0.0f;
#pragma unroll
                    for (int d = 0; d < PER; d++)
                    {
                        s = fmaf(q[g][d], kf[u][d], s);
                    }
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1)
                    {
                        s += __shfl_xor_sync(0xffffffffu, s, offset);
                    }
                    const float top = fmaxf(best[g], s);
                    const float shrink = exp2f(best[g] - top), p = exp2f(s - top);
                    sum[g] = sum[g] * shrink + p;
#pragma unroll
                    for (int d = 0; d < PER; d++)
                    {
                        acc[g][d] = fmaf(p, vf[u][d], acc[g][d] * shrink);
                    }
                    best[g] = top;
                }
            }
        }
    }

    // The block's warps weighed together, then written for the chunk.
#pragma unroll
    for (int g = 0; g < MAX_GROUP; g++)
    {
        if (g < a.group)
        {
#pragma unroll
            for (int d = 0; d < PER; d++)
            {
                shared[warp][g][lane * PER + d] = acc[g][d];
            }
            if (lane == 0)
            {
                shared[warp][g][D] = best[g];
                shared[warp][g][D + 1] = sum[g];
            }
        }
    }
    __syncthreads();
    for (int g = warp; g < a.group; g += WARPS)
    {
        float top = MINUS_INFINITY;
#pragma unroll
        for (int w = 0; w < WARPS; w++)
        {
            top = fmaxf(top, shared[w][g][D]);
        }
        float weights[WARPS], total = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; w++)
        {
            // A warp that saw no keys counts for nothing.
            weights[w] = shared[w][g][D] == MINUS_INFINITY ? 0.0f : exp2f(shared[w][g][D] - top);
            total = fmaf(shared[w][g][D + 1], weights[w], total);
        }
        float* out = a.partial + ((long long)(kv_head * a.group + g) * chunks + piece) * (D + 2);
        for (int d = lane; d < D; d += 32)
        {
            float o = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; w++)
            {
                o = fmaf(shared[w][g][d], weights[w], o);
            }
            out[d] = o;
        }
        if (lane == 0)
        {
            out[D] = top;
            out[D + 1] = total;
        }
    }
}
} // namespace decode

extern "C" __global__ void __launch_bounds__(decode::WARPS * 32) attention_row(const decode::Args a)
{
    decode::chunk(a);
}

// The chunks of each head weighed together. A block a head, a thread a value.
extern "C" __global__ void __launch_bounds__(decode::D) attention_row_combine(const float* partial, int chunks, uint16_t* y)
{
    __shared__ float weights[decode::MAX_CHUNKS];
    __shared__ float reduce[4];
    const int head = blockIdx.x, d = threadIdx.x, lane = d & 31, warp = d >> 5, warps = blockDim.x >> 5;
    const int row = decode::D + 2;
    const float* p = partial + (long long)head * chunks * row;

    // The largest maximum, so every weight is at most 1.
    float top = MINUS_INFINITY;
    for (int c = d; c < chunks; c += blockDim.x)
    {
        top = fmaxf(top, p[c * row + decode::D]);
    }
    top = warp_max(top);
    if (lane == 0)
    {
        reduce[warp] = top;
    }
    __syncthreads();
    top = reduce[0];
    for (int w = 1; w < warps; w++)
    {
        top = fmaxf(top, reduce[w]);
    }
    __syncthreads();

    // Each chunk's weight, and the weighted sums of probabilities added in a fixed order.
    float total = 0.0f;
    for (int c = d; c < chunks; c += blockDim.x)
    {
        const float m = p[c * row + decode::D];
        const float weight = m == MINUS_INFINITY ? 0.0f : exp2f(m - top);
        weights[c] = weight;
        total = fmaf(p[c * row + decode::D + 1], weight, total);
    }
    total = warp_sum(total);
    if (lane == 0)
    {
        reduce[warp] = total;
    }
    __syncthreads();
    total = reduce[0];
    for (int w = 1; w < warps; w++)
    {
        total += reduce[w];
    }

    float o = 0.0f;
#pragma unroll 8
    for (int c = 0; c < chunks; c++)
    {
        o = fmaf(p[c * row + d], weights[c], o);
    }
    store_bf16(y, (long long)head * decode::D + d, o / total);
}
