// C = A Bᵀ + residual in bfloat16 with float sums, for A [m][k] and B [n][k]: the language model reading its prompt.
//
// A block makes a BM x BN tile of C with eight warps. Tiles of A and B are copied to shared memory several steps of K ahead,
// so the copies for later steps overlap the multiplies of this one; rows are swizzled there (16-byte pieces XORed by row), so
// neither the copies nor the fragment loads meet in a memory bank. Addresses are worked out once and a step only adds to them.
// Needs k a multiple of 8 and 16-byte aligned rows. Each output's products are summed in K order whatever the tile, so
// every tile gives the same bits.
#pragma once

#include "tensor_cores.cuh"

// Must match MultiplyArgs in Kernels.cs.
struct MultiplyArgs
{
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* c;
    const uint16_t* residual;   // laid out like C, or null; may be C itself
    int m, n, k;
    int group;                  // 0: blocks run along each row of tiles in turn. Else down this many rows of tiles at a time,
                                // column by column, so blocks running together share their columns of B
};

namespace tiles
{
constexpr int BK = 32;          // of K a step
constexpr int CHUNKS = BK / 8;  // 16-byte pieces of a row a step
constexpr int WARPS = 8;
constexpr int THREADS = 32 * WARPS;

// Two rows share a bank line, and the eight rows one ldmatrix reads, all at the same piece, land in different banks.
__device__ __forceinline__ constexpr int swizzle(int row, int chunk)
{
    return row * BK + ((chunk ^ ((row >> 1) & 3)) << 3);
}

template <int BM, int BN>
__device__ __forceinline__ void run(const MultiplyArgs& g)
{
    // As deep as still lets two blocks share a processor. Must match MakeTile in Kernels.cs.
    constexpr int STAGES = BM + BN >= 256 ? 3 : 4;
    constexpr int ACROSS = BN == 64 ? 2 : 4, DOWN = WARPS / ACROSS;    // warps
    constexpr int WARP_M = BM / DOWN, WARP_N = BN / ACROSS;
    constexpr int MT = WARP_M / 16, NT = WARP_N / 8;                   // 16 x 8 fragments a warp
    constexpr int A_CHUNKS = BM * CHUNKS / THREADS, B_CHUNKS = BN * CHUNKS / THREADS;   // pieces a thread copies a step
    constexpr uint32_t A_BYTES = BM * BK * 2, STAGE_BYTES = (BM + BN) * BK * 2;

    extern __shared__ __align__(128) uint16_t shared[];
    const uint32_t base = shared_address(shared);
    const int M = g.m, N = g.n, K = g.k;

    int tile_m = blockIdx.y, tile_n = blockIdx.x;
    if (g.group > 0)
    {
        const int id = blockIdx.y * gridDim.x + blockIdx.x, per_group = g.group * gridDim.x;
        const int first = id / per_group * g.group, rows = min((int)gridDim.y - first, g.group), local = id % per_group;
        tile_m = first + local % rows;
        tile_n = local / rows;
    }
    const int block_row = tile_m * BM, block_col = tile_n * BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_row = warp / ACROSS * WARP_M, warp_col = warp % ACROSS * WARP_N;

    // This thread's copies: where each lands in stage 0, whether its row exists, and where it comes from, which moves along K.
    uint32_t a_to[A_CHUNKS], b_to[B_CHUNKS];
    bool a_real[A_CHUNKS], b_real[B_CHUNKS];
    const uint16_t* a_from[A_CHUNKS];
    const uint16_t* b_from[B_CHUNKS];
#pragma unroll
    for (int i = 0; i < A_CHUNKS; i++)
    {
        const int index = tid + i * THREADS, row = index / CHUNKS, chunk = index % CHUNKS;
        a_to[i] = base + 2 * swizzle(row, chunk);
        a_real[i] = block_row + row < M;
        a_from[i] = g.a + (a_real[i] ? (long long)(block_row + row) * K : 0) + chunk * 8;
    }
#pragma unroll
    for (int i = 0; i < B_CHUNKS; i++)
    {
        const int index = tid + i * THREADS, row = index / CHUNKS, chunk = index % CHUNKS;
        b_to[i] = base + A_BYTES + 2 * swizzle(row, chunk);
        b_real[i] = block_col + row < N;
        b_from[i] = g.b + (b_real[i] ? (long long)(block_col + row) * K : 0) + chunk * 8;
    }
    auto load_stage = [&](uint32_t offset, int k0)
    {
#pragma unroll
        for (int i = 0; i < A_CHUNKS; i++)
        {
            copy16(a_to[i] + offset, a_from[i], a_real[i] && k0 + (tid + i * THREADS) % CHUNKS * 8 < K);
            a_from[i] += BK;
        }
#pragma unroll
        for (int i = 0; i < B_CHUNKS; i++)
        {
            copy16(b_to[i] + offset, b_from[i], b_real[i] && k0 + (tid + i * THREADS) % CHUNKS * 8 < K);
            b_from[i] += BK;
        }
        commit();
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
    {
#pragma unroll
        for (int j = 0; j < NT; j++)
        {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
        }
    }

    // A warp's first fragments in stage 0, for each 16 of K. Rows 16 apart swizzle alike, so the others are a fixed way on.
    // Of A, lanes 0-15 give rows 0-15 at the first 8 of K and 16-31 the same at the next. Of B, lanes 0-7 give columns 0-7 at
    // the first 8, 8-15 the same at the next, and 16-31 columns 8-15.
    uint32_t a_at[2], b_at[2];
#pragma unroll
    for (int half = 0; half < 2; half++)
    {
        a_at[half] = base + 2 * swizzle(warp_row + (lane & 15), half * 2 + (lane >> 4));
        b_at[half] = base + A_BYTES + 2 * swizzle(warp_col + (lane & 7) + ((lane >> 4) << 3), half * 2 + ((lane >> 3) & 1));
    }
    uint32_t af[2][MT][4], bf[2][NT / 2][4];
    auto load_fragments = [&](int half, uint32_t stage)
    {
#pragma unroll
        for (int i = 0; i < MT; i++)
        {
            ldmatrix4(af[half][i], a_at[half] + stage + i * 16 * BK * 2);
        }
#pragma unroll
        for (int j = 0; j < NT / 2; j++)
        {
            ldmatrix4(bf[half][j], b_at[half] + stage + j * 16 * BK * 2);
        }
    };
    auto multiply = [&](int half)
    {
#pragma unroll
        for (int i = 0; i < MT; i++)
        {
#pragma unroll
            for (int j = 0; j < NT / 2; j++)
            {
                mma(acc[i][2 * j], af[half][i], bf[half][j][0], bf[half][j][1]);
                mma(acc[i][2 * j + 1], af[half][i], bf[half][j][2], bf[half][j][3]);
            }
        }
    };

    const int steps = (K + BK - 1) / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++)
    {
        if (s < steps)
        {
            load_stage(s * STAGE_BYTES, s * BK);
        }
        else
        {
            commit();
        }
    }
    auto after = [](uint32_t stage) { return stage + STAGE_BYTES == STAGES * STAGE_BYTES ? 0 : stage + STAGE_BYTES; };
    uint32_t read = 0, write = (STAGES - 1) * STAGE_BYTES;
    // The wait for the next step comes before this one's last multiplies, and its first fragments load while those run.
    wait<STAGES - 2>();
    __syncthreads();
    load_fragments(0, 0);
    for (int step = 0; step < steps; step++)
    {
        // Every warp had its fragments of the last step before the barrier, so that stage is free to fill again.
        if (step + STAGES - 1 < steps)
        {
            load_stage(write, (step + STAGES - 1) * BK);
        }
        else
        {
            commit();
        }
        write = after(write);
        load_fragments(1, read);
        multiply(0);
        read = after(read);
        wait<STAGES - 2>();
        __syncthreads();
        if (step + 1 < steps)
        {
            load_fragments(0, read);
        }
        multiply(1);
    }
    wait<0>();

    // Each warp passes its sums through its own patch of shared memory, so they leave eight columns at a time.
    constexpr int PITCH = WARP_N + 4;
    constexpr int PASS_ROWS = WARP_M >= 32 && WARPS * 32 * PITCH * 4 <= STAGES * STAGE_BYTES ? 32 : 16;
    static_assert(WARPS * PASS_ROWS * PITCH * 4 <= STAGES * STAGE_BYTES, "the warps' patches must fit in the stages");
    float* patch = reinterpret_cast<float*>(shared) + warp * PASS_ROWS * PITCH;
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < WARP_M / PASS_ROWS; pass++)
    {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < PASS_ROWS / 16; i++)
        {
#pragma unroll
            for (int j = 0; j < NT; j++)
            {
                const float (&d)[4] = acc[pass * (PASS_ROWS / 16) + i][j];
                const int r = i * 16 + (lane >> 2), c = j * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(&patch[r * PITCH + c]) = make_float2(d[0], d[1]);
                *reinterpret_cast<float2*>(&patch[(r + 8) * PITCH + c]) = make_float2(d[2], d[3]);
            }
        }
        __syncwarp();
#pragma unroll
        for (int chunk = lane; chunk < PASS_ROWS * (WARP_N / 8); chunk += 32)
        {
            const int r = chunk / (WARP_N / 8), c = chunk % (WARP_N / 8) * 8;
            const int row = block_row + warp_row + pass * PASS_ROWS + r, col = block_col + warp_col + c;
            if (row >= M || col >= N)
            {
                continue;
            }
            const long long at = (long long)row * N + col;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; e++)
            {
                v[e] = patch[r * PITCH + c + e];
            }
            if (g.residual != nullptr)
            {
                float extra[8];
                unpack8(*reinterpret_cast<const uint4*>(g.residual + at), extra);
#pragma unroll
                for (int e = 0; e < 8; e++)
                {
                    v[e] += extra[e];
                }
            }
            store16(g.c + at, pack8(v));
        }
    }
}
} // namespace tiles

extern "C" __global__ void __launch_bounds__(tiles::THREADS, 2) multiply_128x128(const MultiplyArgs g) { tiles::run<128, 128>(g); }
extern "C" __global__ void __launch_bounds__(tiles::THREADS, 2) multiply_64x128(const MultiplyArgs g) { tiles::run<64, 128>(g); }
extern "C" __global__ void __launch_bounds__(tiles::THREADS, 2) multiply_128x64(const MultiplyArgs g) { tiles::run<128, 64>(g); }
