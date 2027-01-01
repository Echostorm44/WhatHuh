using System.Runtime.InteropServices;
using System.Text;

namespace WhatHuh.Speech;

/// <summary>Must match TYPE_* in common.cuh.</summary>
internal enum DType : byte
{
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
}

internal static class DTypes
{
    public static int Size(DType type) => type switch
    {
        DType.BF16 or DType.F16 => 2,
        _ => 4,
    };
}

/// <summary>Must match UNARY_* in layers.cuh.</summary>
internal enum UnaryOp
{
    Copy = 0,
    Silu = 1,
    Gelu = 2,
}

/// <summary>
/// The speech models' CUDA kernels, loaded from the fatbin embedded in the app. The driver picks the native code for this GPU, or
/// compiles the PTX for one newer than any built for. Every launcher checks its buffers first, so a wrong size is an
/// exception here rather than a silent out-of-bounds write on the GPU.
/// </summary>
internal sealed unsafe class Kernels : IDisposable
{
    private const int Threads = 256, MaximumGridRows = 65535;

    private readonly GpuContext gpu;
    private nint module;
    private readonly nint unary, glu, depthwiseConv, transpose, multiplyFloat, multiplyFew, halve;
    private readonly nint rmsNormFloat, gateFloat, normAndTurn, attendFloat, pickColumns;
    private readonly nint layerNorm, windows, add, attentionScores, attendHeard, narrow;
    private int localBytes;

    public Kernels(GpuContext gpu)
    {
        this.gpu = gpu;
        using Stream stream = typeof(Kernels).Assembly.GetManifestResourceStream("speech.fatbin")
            ?? throw new InvalidOperationException("This build of WhatHuh is missing its GPU kernels.");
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
            throw new NotSupportedException($"WhatHuh's GPU kernels can't run on the {gpu.Device.Name}. Updating the NVIDIA driver usually fixes this.");
        }
        Cuda.Check(result, "Loading the GPU kernels");
        module = loaded;

        unary = Function("unary");
        depthwiseConv = Function("depthwise_conv");
        transpose = Function("transpose");
        multiplyFloat = Function("multiply_float");
        halve = Function("halve");
        glu = Function("glu");
        rmsNormFloat = Function("rms_norm_float");
        gateFloat = Function("gate_float");
        normAndTurn = Function("norm_and_turn");
        attendFloat = Function("attend_float");
        pickColumns = Function("pick_columns");
        multiplyFew = Function("multiply_few");
        layerNorm = Function("layer_norm");
        windows = Function("windows");
        add = Function("add");
        attendHeard = Function("attend_heard");
        narrow = Function("narrow");
        attentionScores = Function("attention_scores");

        // The driver keeps a stack for every thread the GPU can run at once, 1 KB each by default: 250 MB on a large card.
        // These kernels need a few dozen bytes.
        const int stackLimit = 0;
        gpu.SetLimit(stackLimit, Math.Max(16, (localBytes + 15) / 16 * 16));
    }

    /// <summary>y = op(x), which may be the same buffer.</summary>
    public void Unary(GpuStream stream, UnaryOp op, DeviceBuffer x, DeviceBuffer y, long count)
    {
        Require(x, DType.F32, count, nameof(x));
        Require(y, DType.F32, count, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        int code = (int)op;
        void** args = stackalloc void*[4];
        args[0] = &px; args[1] = &py; args[2] = &count; args[3] = &code;
        Launch(unary, Blocks(count), 1, 1, Threads, stream, args, "unary");
    }

    /// <summary>
    /// y = alpha · x Wᵀ + bias + residual in float32, for x [rows][inputs] and W [outputs][inputs]. Bias and residual are
    /// optional, and the residual may be y itself. The weight is float32 or <paramref name="packed"/>, which its size tells.
    /// </summary>
    public void LinearFloat(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer residual, DeviceBuffer y, int rows, int inputs, int outputs, float alpha,
        DType packed)
    {
        Require(x, DType.F32, (long)rows * inputs, nameof(x));
        DType type = weight.Bytes == (long)outputs * inputs * DTypes.Size(packed) ? packed : DType.F32;
        int code = (int)type;
        Require(weight, type, (long)outputs * inputs, nameof(weight));
        Require(y, DType.F32, (long)rows * outputs, nameof(y));
        RequireOptional(bias, DType.F32, outputs, nameof(bias));
        RequireOptional(residual, DType.F32, (long)rows * outputs, nameof(residual));
        const int few = 16;
        if (rows <= few && inputs % 4 == 0)
        {
            ulong px = x.Pointer, pw = weight.Pointer, pb = bias.Pointer, pr = residual.Pointer, py = y.Pointer;
            void** args = stackalloc void*[9];
            args[0] = &px; args[1] = &pw; args[2] = &pb; args[3] = &pr; args[4] = &py; args[5] = &inputs; args[6] = &outputs; args[7] = &alpha; args[8] = &code;
            Launch(multiplyFew, (uint)((outputs + 7) / 8), (uint)rows, 1, Threads, stream, args, "multiply_few");
            return;
        }
        LaunchFloat(multiplyFloat, new FloatArgs
        {
            A = x.Pointer, B = weight.Pointer, C = y.Pointer, Bias = bias.Pointer, Residual = residual.Pointer, M = rows, N = outputs, K = inputs, Alpha = alpha, Type = code,
        }, stream, "multiply_float");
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

    /// <summary>LayerNorm of each float32 row of x [rows][columns].</summary>
    public void LayerNorm(GpuStream stream, DeviceBuffer x, DeviceBuffer weight, DeviceBuffer bias, DeviceBuffer y, int rows, int columns)
    {
        Require(x, DType.F32, (long)rows * columns, nameof(x));
        Require(y, DType.F32, (long)rows * columns, nameof(y));
        Require(weight, DType.F32, columns, nameof(weight));
        Require(bias, DType.F32, columns, nameof(bias));
        ulong px = x.Pointer, pw = weight.Pointer, pb = bias.Pointer, py = y.Pointer;
        void** args = stackalloc void*[5];
        args[0] = &px; args[1] = &pw; args[2] = &pb; args[3] = &py; args[4] = &columns;
        Launch(layerNorm, (uint)rows, 1, 1, Threads, stream, args, "layer_norm");
    }

    /// <summary>
    /// The three rows of x [rows][channels] around every <paramref name="stride"/>th one, zeros past the ends, as [row][channel][3]:
    /// multiplied by a 1D convolution's weight, they're its output.
    /// </summary>
    public void Windows(GpuStream stream, DeviceBuffer x, DeviceBuffer y, int rows, int channels, int stride)
    {
        long count = (long)((rows + stride - 1) / stride) * channels * 3;
        Require(x, DType.F32, (long)rows * channels, nameof(x));
        Require(y, DType.F32, count, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &py; args[2] = &count; args[3] = &rows; args[4] = &channels; args[5] = &stride;
        Launch(windows, Blocks(count), 1, 1, Threads, stream, args, "windows");
    }

    /// <summary>y = a + b, in float32.</summary>
    public void Add(GpuStream stream, DeviceBuffer a, DeviceBuffer b, DeviceBuffer y, long count)
    {
        Require(a, DType.F32, count, nameof(a));
        Require(b, DType.F32, count, nameof(b));
        Require(y, DType.F32, count, nameof(y));
        ulong pa = a.Pointer, pb = b.Pointer, py = y.Pointer;
        void** args = stackalloc void*[4];
        args[0] = &pa; args[1] = &pb; args[2] = &py; args[3] = &count;
        Launch(add, Blocks(count), 1, 1, Threads, stream, args, "add");
    }

    /// <summary>y = x, as float16.</summary>
    public void Narrow(GpuStream stream, DeviceBuffer x, DeviceBuffer y, long count)
    {
        Require(x, DType.F32, count, nameof(x));
        Require(y, DType.F16, count, nameof(y));
        ulong px = x.Pointer, py = y.Pointer;
        void** args = stackalloc void*[3];
        args[0] = &px; args[1] = &py; args[2] = &count;
        Launch(narrow, Blocks(count), 1, 1, Threads, stream, args, "narrow");
    }

    /// <summary>
    /// Attention of every row of q [rows][heads][64] over every row of k and v [keys][heads][64], on the tensor cores. They're float16,
    /// and y is float32.
    /// </summary>
    public void AttendHeard(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer v, DeviceBuffer y, int rows, int keys, int heads)
    {
        const int width = 64, blockRows = 64, threads = 128;
        Require(q, DType.F16, (long)rows * heads * width, nameof(q));
        Require(k, DType.F16, (long)keys * heads * width, nameof(k));
        Require(v, DType.F16, (long)keys * heads * width, nameof(v));
        Require(y, DType.F32, (long)rows * heads * width, nameof(y));
        ulong pq = q.Pointer, pk = k.Pointer, pv = v.Pointer, py = y.Pointer;
        void** args = stackalloc void*[7];
        args[0] = &pq; args[1] = &pk; args[2] = &pv; args[3] = &py; args[4] = &rows; args[5] = &keys; args[6] = &heads;
        Launch(attendHeard, (uint)((rows + blockRows - 1) / blockRows), (uint)heads, 1, threads, stream, args, "attend_heard");
    }

    /// <summary>One head's attention before its softmax: how much each row of q [rows][heads][width] looks at each of the first <paramref name="keys"/> of k.</summary>
    public void AttentionScores(GpuStream stream, DeviceBuffer q, DeviceBuffer k, DeviceBuffer y, int rows, int keys, int heads, int width, int head)
    {
        Require(q, DType.F32, (long)rows * heads * width, nameof(q));
        Require(k, DType.F16, (long)keys * heads * width, nameof(k));
        Require(y, DType.F32, (long)rows * keys, nameof(y));
        ulong pq = q.Pointer, pk = k.Pointer, py = y.Pointer;
        void** args = stackalloc void*[7];
        args[0] = &pq; args[1] = &pk; args[2] = &py; args[3] = &keys; args[4] = &heads; args[5] = &width; args[6] = &head;
        Launch(attentionScores, (uint)rows, 1, 1, Threads, stream, args, "attention_scores");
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

    /// <summary>Must match FloatArgs in multiply_float.cuh.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct FloatArgs
    {
        public ulong A, B, C, Bias, Residual;
        public int M, N, K;
        public float Alpha;
        public int FirstTile, Height, Width, Channels, OutWidth, Type;
    }
}
