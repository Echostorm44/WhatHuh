using System.Runtime.InteropServices;
using System.Text;

namespace WhatHuh.Speech;

internal enum DType : byte
{
    F32,
    BF16,
    I32,
    U8,
}

internal static class DTypes
{
    public static int Size(DType type) => type switch
    {
        DType.F32 or DType.I32 => 4,
        DType.BF16 => 2,
        _ => 1,
    };

    /// <summary>The element-type code the kernels use. Must match TYPE_F32 and TYPE_BF16 in common.cuh.</summary>
    public static int KernelCode(DType type) => type switch
    {
        DType.F32 => 0,
        DType.BF16 => 2,
        _ => throw new NotSupportedException($"Kernels don't take {type} values."),
    };
}

/// <summary>Must match UNARY_* in layers.cuh.</summary>
internal enum UnaryOp
{
    Copy = 0,
    Silu = 1,
    Relu = 2,
}

/// <summary>
/// Canary's CUDA kernels, loaded from the fatbin embedded in the app. The driver picks the native code for this GPU, or
/// compiles the PTX for one newer than any built for. Every launcher checks its buffers first, so a wrong size is an
/// exception here rather than a silent out-of-bounds write on the GPU.
/// </summary>
internal sealed unsafe class Kernels : IDisposable
{
    private const int Threads = 256, WarpRows = 8, MaximumGridRows = 65535;

    /// <summary>1 / ln 2: the attention kernels take powers of two.</summary>
    private const float Log2E = 1.4426950408889634f;

    private readonly GpuContext gpu;
    private nint module;
    private readonly nint unary, multiplyValues, depthwiseConv, softmax, layerNorm, rmsNorm, transpose, embed, pickToken;
    private readonly nint multiplyFloat, halve, attention, attentionRow, attentionRowCombine, headNormRope, speechAttention, glu;
    private readonly nint rmsNormFloat, gateFloat, normAndTurn, attendFloat, pickColumns, multiplyFew;
    private readonly nint multiplyRow, multiplyRowGated;
    private readonly Tile big, flat, narrow;
    private int localBytes;

    private readonly record struct Tile(nint Function, int Rows, int Columns, int SharedBytes);

    /// <summary>One weight of a weight-bound multiplyValues, [<paramref name="Columns"/>][K], and where its products go.</summary>
    public readonly record struct Part(DeviceBuffer Weight, DeviceBuffer Output, int Columns);

    public Kernels(GpuContext gpu)
    {
        this.gpu = gpu;
        using Stream stream = typeof(Kernels).Assembly.GetManifestResourceStream("speech.fatbin")
            ?? throw new InvalidOperationException("This build of WhatHuh is missing Canary's GPU kernels.");
        byte[] image = new byte[stream.Length];
        stream.ReadExactly(image);
        gpu.Bind();
        CuResult result;
        nint loaded;
        fixed (byte* data = image)
        {
            result = Cuda.ModuleLoadData(&loaded, data);
        }
        if (result is CuResult.NoBinaryForGpu or CuResult.InvalidImage)
        {
            throw new NotSupportedException($"Canary's GPU kernels can't run on the {gpu.Device.Name}. Updating the NVIDIA driver usually fixes this.");
        }
        Cuda.Check(result, "Loading Canary's GPU kernels");
        module = loaded;

        unary = Function("unary");
        multiplyValues = Function("multiply_values");
        depthwiseConv = Function("depthwise_conv");
        softmax = Function("softmax");
        layerNorm = Function("layer_norm");
        rmsNorm = Function("rms_norm");
        transpose = Function("transpose");
        embed = Function("embed");
        pickToken = Function("pick_token");
        multiplyFloat = Function("multiply_float");
        halve = Function("halve");
        attention = Function("attention");
        attentionRow = Function("attention_row");
        attentionRowCombine = Function("attention_row_combine");
        headNormRope = Function("head_norm_rope");
        speechAttention = Function("speech_attention");
        glu = Function("glu");
        rmsNormFloat = Function("rms_norm_float");
        gateFloat = Function("gate_float");
        normAndTurn = Function("norm_and_turn");
        attendFloat = Function("attend_float");
        pickColumns = Function("pick_columns");
        multiplyFew = Function("multiply_few");
        multiplyRow = Function("multiply_row");
        multiplyRowGated = Function("multiply_row_gated");
        big = MakeTile("multiply_128x128", 128, 128);
        flat = MakeTile("multiply_64x128", 64, 128);
        narrow = MakeTile("multiply_128x64", 128, 64);

        // The driver keeps a stack for every thread the GPU can run at once, 1 KB each by default: 250 MB on a large card.
        // These kernels need a few dozen bytes.
        const int stackLimit = 0;
        gpu.SetLimit(stackLimit, Math.Max(16, (localBytes + 15) / 16 * 16));
    }

    /// <summary>y = op(x), converting between element types on the way.</summary>
    public void Unary(GpuStream stream, UnaryOp op, DeviceBuffer x, DType xType, DeviceBuffer y, DType yType, long count)
    {
        Require(x, xType, count, nameof(x));
        Require(y, yType, count, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        int xt = DTypes.KernelCode(xType), yt = DTypes.KernelCode(yType), o = (int)op;
        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &xt; args[2] = &py; args[3] = &yt; args[4] = &count; args[5] = &o;
        Launch(unary, Blocks(count), 1, 1, Threads, stream, args, "unary");
    }

    /// <summary>x = x · w, value by value, in bfloat16.</summary>
    public void Multiply(GpuStream stream, DeviceBuffer x, DeviceBuffer w, long count)
    {
        Require(x, DType.BF16, count, nameof(x));
        Require(w, DType.BF16, count, nameof(w));
        ulong px = x.Pointer, pw = w.Pointer;
        void** args = stackalloc void*[3];
        args[0] = &px; args[1] = &pw; args[2] = &count;
        Launch(multiplyValues, Blocks(count), 1, 1, Threads, stream, args, "multiply_values");
    }

    /// <summary>Each row of x, [rows][columns] float32, made into probabilities in place.</summary>
    public void Softmax(GpuStream stream, DeviceBuffer x, int rows, int columns)
    {
        Require(x, DType.F32, (long)rows * columns, nameof(x));
        ulong px = x.Pointer;
        void** args = stackalloc void*[2];
        args[0] = &px; args[1] = &columns;
        Launch(softmax, (uint)rows, 1, 1, Threads, stream, args, "softmax");
    }

    /// <summary>LayerNorm over each row, in float32.</summary>
    public void LayerNorm(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer y, int rows, int columns, float epsilon)
    {
        Require(x, DType.F32, (long)rows * columns, nameof(x));
        Require(y, DType.F32, (long)rows * columns, nameof(y));
        Require(weight, DType.F32, columns, nameof(weight));
        Require(bias, DType.F32, columns, nameof(bias));
        ulong px = x.Pointer, pw = weight.Pointer, pb = bias.Pointer, py = y.Pointer;
        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &pw; args[2] = &pb; args[3] = &py; args[4] = &columns; args[5] = &epsilon;
        Launch(layerNorm, (uint)rows, 1, 1, Threads, stream, args, "layer_norm");
    }

    /// <summary>RMSNorm over each row of up to 2,048 values, in bfloat16.</summary>
    public void RmsNorm(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer y, int rows, int columns, float epsilon)
    {
        if (columns is <= 0 or > 2048 || columns % 8 != 0)
        {
            throw new ArgumentException($"The RMS norm doesn't take rows of {columns}.");
        }
        Require(x, DType.BF16, (long)rows * columns, nameof(x));
        Require(y, DType.BF16, (long)rows * columns, nameof(y));
        Require(weight, DType.BF16, columns, nameof(weight));
        RequireAligned(x, weight, y);
        ulong px = x.Pointer, pw = weight.Pointer, py = y.Pointer;
        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &pw; args[2] = &py; args[3] = &rows; args[4] = &columns; args[5] = &epsilon;
        Launch(rmsNorm, (uint)((rows + WarpRows - 1) / WarpRows), 1, 1, 32 * WarpRows, stream, args, "rms_norm");
    }

    /// <summary>
    /// y = alpha · x Wᵀ + bias + residual in float32, for x [rows][inputs] and W [outputs][inputs]. Bias and residual are
    /// optional, and the residual may be y itself. The weight may be packed as bfloat16, which its size tells.
    /// </summary>
    public void LinearFloat(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer residual, DeviceBuffer y, int rows, int inputs, int outputs, float alpha)
    {
        Require(x, DType.F32, (long)rows * inputs, nameof(x));
        int packed = weight.Bytes == (long)outputs * inputs * sizeof(ushort) ? 1 : 0;
        Require(weight, packed == 1 ? DType.BF16 : DType.F32, (long)outputs * inputs, nameof(weight));
        Require(y, DType.F32, (long)rows * outputs, nameof(y));
        RequireOptional(bias, DType.F32, outputs, nameof(bias));
        RequireOptional(residual, DType.F32, (long)rows * outputs, nameof(residual));
        const int few = 16;
        if (rows <= few)
        {
            ulong px = x.Pointer, pw = weight.Pointer, pb = bias.Pointer, pr = residual.Pointer, py = y.Pointer;
            void** args = stackalloc void*[9];
            args[0] = &px; args[1] = &pw; args[2] = &pb; args[3] = &pr; args[4] = &py; args[5] = &inputs; args[6] = &outputs; args[7] = &alpha; args[8] = &packed;
            Launch(multiplyFew, (uint)outputs, (uint)rows, 1, Threads, stream, args, "multiply_few");
            return;
        }
        LaunchFloat(multiplyFloat, new FloatArgs
        {
            A = x.Pointer, B = weight.Pointer, C = y.Pointer, Bias = bias.Pointer, Residual = residual.Pointer, M = rows, N = outputs, K = inputs, Alpha = alpha, Packed = packed,
        }, stream, "multiply_float");
    }

    /// <summary>
    /// y = x Wᵀ + residual in bfloat16, for x [rows][inputs] and W [outputs][inputs], both widths multiples of 8. The residual
    /// is optional and may be y itself.
    /// </summary>
    public void Linear(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer y, int rows, int inputs, int outputs, DeviceBuffer residual = default)
    {
        if (inputs % 8 != 0 || outputs % 8 != 0)
        {
            throw new ArgumentException($"A bfloat16 multiply takes widths in multiples of 8, not {inputs} and {outputs}.");
        }
        Require(x, DType.BF16, (long)rows * inputs, nameof(x));
        Require(weight, DType.BF16, (long)outputs * inputs, nameof(weight));
        Require(y, DType.BF16, (long)rows * outputs, nameof(y));
        RequireOptional(residual, DType.BF16, (long)rows * outputs, nameof(residual));
        RequireAligned(x, weight, y, residual);
        // Every tile gives the same result, so this only decides how fast it comes: how evenly the tiles fill the GPU, times
        // how much of each is real work, with an edge to the big one for doing more work per byte loaded.
        int processors = gpu.Device.Multiprocessors;
        double Score(Tile t)
        {
            long columns = (outputs + t.Columns - 1) / t.Columns, tiles = (long)((rows + t.Rows - 1) / t.Rows) * columns;
            long busiest = (tiles + processors - 1) / processors;
            return (double)tiles / (busiest * processors) * outputs / (columns * t.Columns) * (t == big ? 1.1 : 1);
        }
        Tile tile = Score(flat) > Score(big) ? flat : big;
        tile = Score(narrow) > Score(tile) ? narrow : tile;
        int down = (rows + tile.Rows - 1) / tile.Rows;
        // Blocks sweep the weight a few rows of tiles at a time when it's too big for the GPU's cache.
        long room = (gpu.Device.L2Bytes > 0 ? gpu.Device.L2Bytes : 4L << 20) / 2;
        var args = new MultiplyArgs
        {
            A = x.Pointer, B = weight.Pointer, C = y.Pointer, Residual = residual.Pointer, M = rows, N = outputs, K = inputs,
            Group = (long)outputs * inputs * sizeof(ushort) <= room || down <= 1 ? 0 : (long)rows * inputs * sizeof(ushort) <= room ? down : 16,
        };
        void** pointers = stackalloc void*[1];
        pointers[0] = &args;
        gpu.Bind();
        Cuda.Check(Cuda.LaunchKernel(tile.Function, (uint)((outputs + tile.Columns - 1) / tile.Columns), (uint)down, 1, Threads, 1, 1, (uint)tile.SharedBytes,
            stream.Handle, pointers, null), "Launching a matrix multiply");
    }

    /// <summary>A 3 x 3 convolution with stride 2 over one NHWC float32 image, a pixel of zeros all round.</summary>
    public void Halve(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer y, int height, int width, int channels, int outputs)
    {
        int outWidth = (width + 1) / 2, pixels = (height + 1) / 2 * outWidth, k = 3 * 3 * channels;
        Require(x, DType.F32, (long)height * width * channels, nameof(x));
        Require(weight, DType.F32, (long)outputs * k, nameof(weight));
        Require(bias, DType.F32, outputs, nameof(bias));
        Require(y, DType.F32, (long)pixels * outputs, nameof(y));
        LaunchFloat(halve, new FloatArgs
        {
            A = x.Pointer, B = weight.Pointer, C = y.Pointer, Bias = bias.Pointer, M = pixels, N = outputs, K = k, Alpha = 1,
            Height = height, Width = width, Channels = channels, OutWidth = outWidth,
        }, stream, "halve");
    }

    /// <summary>A depthwise convolution of one NHWC float32 image, zeros all round: weights [channels][kernelH][kernelW].</summary>
    public void DepthwiseConv(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer y, int height, int width, int channels,
        int kernelH, int kernelW, int stride)
    {
        int outHeight = (height + kernelH / 2 * 2 - kernelH) / stride + 1, outWidth = (width + kernelW / 2 * 2 - kernelW) / stride + 1;
        long count = (long)outHeight * outWidth * channels;
        Require(x, DType.F32, (long)height * width * channels, nameof(x));
        Require(weight, DType.F32, (long)channels * kernelH * kernelW, nameof(weight));
        Require(bias, DType.F32, channels, nameof(bias));
        Require(y, DType.F32, count, nameof(y));
        ulong px = x.Pointer, pw = weight.Pointer, pb = bias.Pointer, py = y.Pointer;
        void** args = stackalloc void*[12];
        args[0] = &px; args[1] = &pw; args[2] = &pb; args[3] = &py; args[4] = &height; args[5] = &width; args[6] = &channels;
        args[7] = &outHeight; args[8] = &outWidth; args[9] = &kernelH; args[10] = &kernelW; args[11] = &stride;
        Launch(depthwiseConv, Blocks(count), 1, 1, Threads, stream, args, "depthwise_conv");
    }

    /// <summary>y[b] = x[b]ᵀ for a batch of rows x columns float32 matrices.</summary>
    public void Transpose(GpuStream stream, DeviceBuffer x, DeviceBuffer y, int batch, int rows, int columns)
    {
        Require(x, DType.F32, (long)batch * rows * columns, nameof(x));
        Require(y, DType.F32, (long)batch * rows * columns, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        void** args = stackalloc void*[4];
        args[0] = &px; args[1] = &py; args[2] = &rows; args[3] = &columns;
        gpu.Bind();
        Cuda.Check(Cuda.LaunchKernel(transpose, (uint)((columns + 31) / 32), (uint)((rows + 31) / 32), (uint)batch, 32, 8, 1, 0, stream.Handle, args, null), "Launching transpose");
    }

    /// <summary>The bfloat16 table's rows for some tokens.</summary>
    public void Embed(GpuStream stream, DeviceBuffer table, int tableRows, DeviceBuffer ids, DeviceBuffer y, int tokens, int width)
    {
        Require(table, DType.BF16, (long)tableRows * width, nameof(table));
        Require(ids, DType.I32, tokens, nameof(ids));
        Require(y, DType.BF16, (long)tokens * width, nameof(y));
        ulong pt = table.Pointer, pi = ids.Pointer, py = y.Pointer;
        void** args = stackalloc void*[5];
        args[0] = &pt; args[1] = &pi; args[2] = &py; args[3] = &tokens; args[4] = &width;
        Launch(embed, Blocks((long)tokens * width), 1, 1, Threads, stream, args, "embed");
    }

    /// <summary>
    /// One bfloat16 row times up to three weights at once, on a kernel laid out for the memory bus: reading the weights is all
    /// the work there is. Gated takes a gate and an up projection and writes silu(gate) · up to the first's output. The
    /// residual, for a single weight, may be its output.
    /// </summary>
    public void MultiplyRow(GpuStream stream, DeviceBuffer x, int k, ReadOnlySpan<Part> parts, bool gated = false, DeviceBuffer residual = default)
    {
        if (parts.Length is < 1 or > 3 || k % 8 != 0 || (gated && (parts.Length != 2 || parts[0].Columns != parts[1].Columns)) || (!residual.IsNone && parts.Length > 1))
        {
            throw new ArgumentException("Those weights can't be multiplied together.");
        }
        Require(x, DType.BF16, k, nameof(x));
        RequireAligned(x);
        var args = new RowArgs { X = x.Pointer, Residual = residual.Pointer, K = k, Count = parts.Length };
        int columns = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            Part p = parts[i];
            Require(p.Weight, DType.BF16, (long)p.Columns * k, "weight");
            RequireAligned(p.Weight);
            if (!gated || i == 0)
            {
                Require(p.Output, DType.BF16, p.Columns, "output");
            }
            (&args.First)[i] = new RowPart { Weight = p.Weight.Pointer, Output = p.Output.Pointer, Columns = p.Columns };
            columns = gated ? p.Columns : columns + p.Columns;
        }
        RequireOptional(residual, DType.BF16, columns, nameof(residual));
        // Warps sharing a column's K: as many as leave each lane about four 16-byte loads or more, up to the block's eight.
        int split = 1;
        while (split < 8 && k / 8 / (32 * split * 2) >= 4)
        {
            split *= 2;
        }
        args.Split = split;
        void** pointers = stackalloc void*[1];
        pointers[0] = &args;
        int perBlock = 8 / split;
        Launch(gated ? multiplyRowGated : multiplyRow, (uint)((columns + perBlock - 1) / perBlock), 1, 1, 8 * 32, stream, pointers, "multiply_row");
    }

    /// <summary>
    /// The likeliest token by its bfloat16 logits (the first on a tie), written to ids[<paramref name="step"/>] and straight
    /// into pinned memory, so the CPU reads it once the stream gets past this, with no copy.
    /// </summary>
    public void PickToken(GpuStream stream, DeviceBuffer logits, int vocabulary, DeviceBuffer ids, int step, PinnedBuffer host)
    {
        Require(logits, DType.BF16, vocabulary, nameof(logits));
        Require(ids, DType.I32, step + 1L, nameof(ids));
        ulong pl = logits.Pointer, pi = ids.Pointer, ph = (ulong)host.Pointer;
        void** args = stackalloc void*[5];
        args[0] = &pl; args[1] = &vocabulary; args[2] = &pi; args[3] = &step; args[4] = &ph;
        Launch(pickToken, 1, 1, 1, 1024, stream, args, "pick_token");
    }

    /// <summary>
    /// Causal attention of a whole prompt over itself: q [rows][heads][128], k and v [rows][keyHeads][128], bfloat16. Each key
    /// head serves heads / keyHeads query heads.
    /// </summary>
    public void Attention(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer v, DeviceBuffer y, int rows, int heads, int keyHeads)
    {
        int width = heads * HeadWidth, keyWidth = keyHeads * HeadWidth;
        Require(q, DType.BF16, (long)rows * width, nameof(q));
        Require(k, DType.BF16, (long)rows * keyWidth, nameof(k));
        Require(v, DType.BF16, (long)rows * keyWidth, nameof(v));
        Require(y, DType.BF16, (long)rows * width, nameof(y));
        RequireAligned(q, k, v, y);
        var args = new PromptArgs
        {
            Q = q.Pointer, K = k.Pointer, V = v.Pointer, Y = y.Pointer, Rows = rows, Width = width, KeyWidth = keyWidth, Group = heads / keyHeads,
            ScaleLog2 = 1.0f / MathF.Sqrt(HeadWidth) * Log2E,
        };
        void** pointers = stackalloc void*[1];
        pointers[0] = &args;
        Launch(attention, (uint)((rows + 63) / 64), (uint)heads, 1, 128, stream, pointers, "attention");
    }

    /// <summary>
    /// Attention of one new token, q [heads][128], over <paramref name="keys"/> cached keys and values, bfloat16. The keys are
    /// split between blocks, so the whole GPU works on them.
    /// </summary>
    public void AttentionRow(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer v, DeviceBuffer y, int keys, int heads, int keyHeads, DevicePool pool)
    {
        int keyWidth = keyHeads * HeadWidth;
        Require(q, DType.BF16, (long)heads * HeadWidth, nameof(q));
        Require(k, DType.BF16, (long)keys * keyWidth, nameof(k));
        Require(v, DType.BF16, (long)keys * keyWidth, nameof(v));
        Require(y, DType.BF16, (long)heads * HeadWidth, nameof(y));
        RequireAligned(q, k, v, y);
        // About four blocks a processor, with at least 16 keys each and at most 256 blocks a head (decode::MAX_CHUNKS).
        int wanted = Math.Max(1, 4 * gpu.Device.Multiprocessors / keyHeads);
        int chunk = Math.Max(Math.Max(16, (keys + wanted - 1) / wanted), (keys + 255) / 256);
        int chunks = (keys + chunk - 1) / chunk;
        DeviceBuffer partial = pool.Rent((long)heads * chunks * (HeadWidth + 2), DType.F32);
        var a = new RowAttentionArgs
        {
            Q = q.Pointer, K = k.Pointer, V = v.Pointer, Partial = partial.Pointer, Keys = keys, Chunk = chunk, Group = heads / keyHeads,
            ScaleLog2 = 1.0f / MathF.Sqrt(HeadWidth) * Log2E,
        };
        void** args = stackalloc void*[1];
        args[0] = &a;
        Launch(attentionRow, (uint)keyHeads, (uint)chunks, 1, 4 * 32, stream, args, "attention_row");
        ulong pp = partial.Pointer, py = y.Pointer;
        void** combine = stackalloc void*[3];
        combine[0] = &pp; combine[1] = &chunks; combine[2] = &py;
        Launch(attentionRowCombine, (uint)heads, 1, 1, HeadWidth, stream, combine, "attention_row_combine");
        pool.Return(partial);
    }

    /// <summary>The width of each of the language model's attention heads.</summary>
    public const int HeadWidth = 128;

    /// <summary>
    /// Queries and keys made ready for attention, in place: each head RMS-normed on its own, then turned by
    /// <paramref name="angles"/>, [row][64][cos, sin].
    /// </summary>
    public void HeadNormRope(GpuStream stream, DeviceBuffer q, int heads, DeviceBuffer k, int keyHeads, int rows, DeviceBuffer qNorm, DeviceBuffer kNorm,
        DeviceBuffer angles, float epsilon)
    {
        int qWidth = heads * HeadWidth, kWidth = keyHeads * HeadWidth;
        Require(q, DType.BF16, (long)rows * qWidth, nameof(q));
        Require(k, DType.BF16, (long)rows * kWidth, nameof(k));
        Require(qNorm, DType.BF16, HeadWidth, nameof(qNorm));
        Require(kNorm, DType.BF16, HeadWidth, nameof(kNorm));
        Require(angles, DType.F32, (long)rows * HeadWidth, nameof(angles));
        RequireAligned(q, k, qNorm, kNorm);
        ulong pq = q.Pointer, pk = k.Pointer, pqn = qNorm.Pointer, pkn = kNorm.Pointer, pa = angles.Pointer;
        void** args = stackalloc void*[9];
        args[0] = &pq; args[1] = &heads; args[2] = &pk; args[3] = &keyHeads; args[4] = &rows; args[5] = &pqn; args[6] = &pkn; args[7] = &pa; args[8] = &epsilon;
        Launch(headNormRope, (uint)(((long)rows * (heads + keyHeads) + 7) / 8), 1, 1, 256, stream, args, "head_norm_rope");
    }

    /// <summary>
    /// The encoders' attention, float32, in blocks of rows that attend only to themselves. Query i scores key j with q · k plus
    /// a term for how far apart they are, from position row center + sign (i - j) (see speech_attention.cuh).
    /// </summary>
    public void SpeechAttention(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer v, DeviceBuffer contentBias, DeviceBuffer positionBias, DeviceBuffer positions,
        DeviceBuffer y, int rows, int block, int heads, int width, int positionStride, int positionHead, int center, int sign)
    {
        const int mostKeys = 2048;
        if (Math.Min(block, rows) > mostKeys)
        {
            throw new ArgumentException($"Speech attention takes at most {mostKeys} keys.");
        }
        long count = (long)rows * heads * width;
        Require(q, DType.F32, count, nameof(q));
        Require(k, DType.F32, count, nameof(k));
        Require(v, DType.F32, count, nameof(v));
        Require(y, DType.F32, count, nameof(y));
        RequireOptional(contentBias, DType.F32, heads * width, nameof(contentBias));
        RequireOptional(positionBias, DType.F32, heads * width, nameof(positionBias));
        int reach = Math.Min(block, rows) - 1;
        if (center < reach)
        {
            throw new ArgumentException("The positions don't reach far enough back.");
        }
        Require(positions, DType.F32, (long)(center + reach + 1) * positionStride, nameof(positions));
        ulong pq = q.Pointer, pk = k.Pointer, pv = v.Pointer, pc = contentBias.Pointer, pp = positionBias.Pointer, pt = positions.Pointer, py = y.Pointer;
        float scale = 1.0f / MathF.Sqrt(width);
        void** args = stackalloc void*[16];
        args[0] = &pq; args[1] = &pk; args[2] = &pv; args[3] = &pc; args[4] = &pp; args[5] = &pt; args[6] = &py; args[7] = &rows; args[8] = &block;
        args[9] = &heads; args[10] = &width; args[11] = &positionStride; args[12] = &positionHead; args[13] = &center; args[14] = &sign; args[15] = &scale;
        Launch(speechAttention, (uint)rows, (uint)heads, 1, Threads, stream, args, "speech_attention");
    }

    /// <summary>RMSNorm of each float32 row of x [rows][columns].</summary>
    public void RmsNormFloat(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer y, int rows, int columns, float epsilon)
    {
        Require(x, DType.F32, (long)rows * columns, nameof(x));
        Require(y, DType.F32, (long)rows * columns, nameof(y));
        Require(weight, DType.F32, columns, nameof(weight));
        ulong px = x.Pointer, pw = weight.Pointer, py = y.Pointer;
        void** args = stackalloc void*[5];
        args[0] = &px; args[1] = &pw; args[2] = &py; args[3] = &columns; args[4] = &epsilon;
        Launch(rmsNormFloat, (uint)rows, 1, 1, Threads, stream, args, "rms_norm_float");
    }

    /// <summary>y[i][c] = x[i][from[c]], of float32 things <paramref name="width"/> wide.</summary>
    public void PickColumns(GpuStream stream, DeviceBuffer x, DeviceBuffer from, DeviceBuffer y, int rows, int columns, int width)
    {
        long count = (long)rows * columns * width;
        Require(x, DType.F32, count, nameof(x));
        Require(y, DType.F32, count, nameof(y));
        Require(from, DType.I32, columns, nameof(from));
        ulong px = x.Pointer, pf = from.Pointer, py = y.Pointer;
        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &pf; args[2] = &py; args[3] = &rows; args[4] = &columns; args[5] = &width;
        Launch(pickColumns, Blocks(count), 1, 1, Threads, stream, args, "pick_columns");
    }

    /// <summary>gate = silu(gate) · up, in float32.</summary>
    public void GateFloat(GpuStream stream, DeviceBuffer gate, DeviceBuffer up, long count)
    {
        Require(gate, DType.F32, count, nameof(gate));
        Require(up, DType.F32, count, nameof(up));
        ulong pg = gate.Pointer, pu = up.Pointer;
        void** args = stackalloc void*[3];
        args[0] = &pg; args[1] = &pu; args[2] = &count;
        Launch(gateFloat, Blocks(count), 1, 1, Threads, stream, args, "gate_float");
    }

    /// <summary>
    /// Float32 queries or keys made ready for attention, in place: each head RMS-normed on its own, then turned by
    /// <paramref name="angles"/>, [row][cosines, then sines], if there are any.
    /// </summary>
    public void NormAndTurn(GpuStream stream, DeviceBuffer x, int rows, int heads, int width, DeviceBuffer weight, DeviceBuffer angles, float epsilon)
    {
        Require(x, DType.F32, (long)rows * heads * width, nameof(x));
        Require(weight, DType.F32, width, nameof(weight));
        RequireOptional(angles, DType.F32, (long)rows * width, nameof(angles));
        ulong px = x.Pointer, pw = weight.Pointer, pa = angles.Pointer;
        int total = rows * heads;
        void** args = stackalloc void*[7];
        args[0] = &px; args[1] = &total; args[2] = &heads; args[3] = &width; args[4] = &pw; args[5] = &pa; args[6] = &epsilon;
        Launch(normAndTurn, Blocks((long)total * 32), 1, 1, Threads, stream, args, "norm_and_turn");
    }

    /// <summary>
    /// Float32 attention of q [rows][heads][width] over the first <paramref name="keys"/> rows of k and v [keys][keyHeads][width]. With
    /// <paramref name="texts"/> it's causal: rows are [token][text], each attending to its own text up to itself, and keys are [tokens][texts].
    /// </summary>
    public void AttendFloat(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer v, DeviceBuffer y, int rows, int keys, int heads, int keyHeads, int width, int texts = 0)
    {
        const int mostKeys = 4096, mostWidth = 160;
        int tokens = keys / Math.Max(1, texts);
        if (tokens > mostKeys || width > mostWidth || heads % keyHeads != 0)
        {
            throw new ArgumentException($"Attention takes at most {mostKeys} keys and heads {mostWidth} wide.");
        }
        Require(q, DType.F32, (long)rows * heads * width, nameof(q));
        Require(y, DType.F32, (long)rows * heads * width, nameof(y));
        Require(k, DType.F32, (long)keys * keyHeads * width, nameof(k));
        Require(v, DType.F32, (long)keys * keyHeads * width, nameof(v));
        ulong pq = q.Pointer, pk = k.Pointer, pv = v.Pointer, py = y.Pointer;
        int first = texts == 0 ? 0 : tokens - rows / texts;
        void** args = stackalloc void*[10];
        args[0] = &pq; args[1] = &pk; args[2] = &pv; args[3] = &py; args[4] = &keys; args[5] = &heads; args[6] = &keyHeads; args[7] = &width;
        args[8] = &texts; args[9] = &first;
        Launch(attendFloat, (uint)rows, (uint)heads, 1, Threads, stream, args, "attend_float");
    }

    /// <summary>y = x's left half times the sigmoid of its right half, x [rows][2 width], float32.</summary>
    public void Glu(GpuStream stream, DeviceBuffer x, DeviceBuffer y, long rows, int width)
    {
        Require(x, DType.F32, rows * width * 2, nameof(x));
        Require(y, DType.F32, rows * width, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        void** args = stackalloc void*[4];
        args[0] = &px; args[1] = &py; args[2] = &rows; args[3] = &width;
        Launch(glu, Blocks(rows * width), 1, 1, Threads, stream, args, "glu");
    }

    public void Dispose()
    {
        if (module != 0)
        {
            gpu.Bind();
            Cuda.ModuleUnload(module);
            module = 0;
        }
    }

    // Float32 multiplies and convolutions: 64 x 64 tiles, in stretches of what one grid takes.
    private void LaunchFloat(nint function, FloatArgs args, GpuStream stream, string name)
    {
        const int tile = 64;
        int down = (args.M + tile - 1) / tile;
        void** pointers = stackalloc void*[1];
        pointers[0] = &args;
        for (int first = 0; first < down; first += MaximumGridRows)
        {
            args.FirstTile = first;
            Launch(function, (uint)((args.N + tile - 1) / tile), (uint)Math.Min(MaximumGridRows, down - first), 1, Threads, stream, pointers, name);
        }
    }

    private Tile MakeTile(string name, int rows, int columns)
    {
        const int step = 32, maxDynamicSharedSize = 8;
        nint function = Function(name);
        // The pipeline's stages: both sides' next 32 values of K, three or four deep (see tiles::run).
        int shared = (rows + columns >= 256 ? 3 : 4) * (rows + columns) * step * sizeof(ushort);
        Cuda.Check(Cuda.FuncSetAttribute(function, maxDynamicSharedSize, shared), $"Preparing kernel {name}");
        return new Tile(function, rows, columns, shared);
    }

    private nint Function(string name)
    {
        const int localSize = 3;
        nint function;
        int local;
        fixed (byte* text = Encoding.ASCII.GetBytes(name + "\0"))
        {
            Cuda.Check(Cuda.ModuleGetFunction(&function, module, text), $"Finding kernel {name}");
        }
        Cuda.Check(Cuda.FuncGetAttribute(&local, localSize, function), $"Reading kernel {name}");
        localBytes = Math.Max(localBytes, local);
        return function;
    }

    // Enough blocks to fill every processor several times over; the kernels' loops cover the rest.
    private uint Blocks(long count) => (uint)Math.Max(1, Math.Min((count + Threads - 1) / Threads, gpu.Device.Multiprocessors * 32L));

    private void Launch(nint function, uint gridX, uint gridY, uint gridZ, uint threads, GpuStream stream, void** args, string name)
    {
        gpu.Bind();
        Cuda.Check(Cuda.LaunchKernel(function, gridX, gridY, gridZ, threads, 1, 1, 0, stream.Handle, args, null), $"Launching {name}");
    }

    private static void Require(DeviceBuffer buffer, DType type, long count, string name)
    {
        long needed = count * DTypes.Size(type);
        if (buffer.IsNone || count <= 0 || needed > buffer.Bytes)
        {
            throw new ArgumentException($"{name} needs {needed} bytes but its buffer has {buffer.Bytes}.", name);
        }
    }

    private static void RequireOptional(DeviceBuffer buffer, DType type, long count, string name)
    {
        if (!buffer.IsNone)
        {
            Require(buffer, type, count, name);
        }
    }

    // The bfloat16 kernels load 16 bytes at a time.
    private static void RequireAligned(params ReadOnlySpan<DeviceBuffer> buffers)
    {
        foreach (DeviceBuffer buffer in buffers)
        {
            if (buffer.Pointer % 16 != 0)
            {
                throw new ArgumentException("That buffer isn't 16-byte aligned.");
            }
        }
    }

    /// <summary>Must match MultiplyArgs in multiply.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct MultiplyArgs
    {
        public ulong A, B, C, Residual;
        public int M, N, K, Group;
    }

    /// <summary>Must match FloatArgs in multiply_float.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct FloatArgs
    {
        public ulong A, B, C, Bias, Residual;
        public int M, N, K;
        public float Alpha;
        public int FirstTile, Height, Width, Channels, OutWidth, Packed;
    }

    /// <summary>Must match prompt::Args in attention.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct PromptArgs
    {
        public ulong Q, K, V, Y;
        public int Rows, Width, KeyWidth, Group;
        public float ScaleLog2;
    }

    /// <summary>Must match decode::Args in attention.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct RowAttentionArgs
    {
        public ulong Q, K, V, Partial;
        public int Keys, Chunk, Group;
        public float ScaleLog2;
    }

    /// <summary>Must match row::Part in row.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct RowPart
    {
        public ulong Weight, Output;
        public long Columns;
    }

    /// <summary>Must match row::Args in row.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct RowArgs
    {
        public RowPart First, Second, Third;
        public ulong X, Residual;
        public int K, Count, Split;
    }
}
