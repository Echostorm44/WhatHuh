namespace WhatHuh.Speech;

/// <summary>The GPU, its kernels and its working memory.</summary>
internal sealed class Gpu : IDisposable
{
    private const long MostWorkingMemory = 8L << 30;

    public GpuContext Context { get; }
    public Kernels Kernels { get; }
    public GpuStream Stream { get; }
    public DevicePool Pool { get; }

    /// <summary>Float32 layers.</summary>
    public Layers F { get; }

    /// <param name="packed">What the model's large weights are stored as.</param>
    public Gpu(DType packed)
    {
        GpuReport report = GpuDetection.Detect();
        Context = GpuContext.Open(report.Best ?? throw new NotSupportedException(report.Problem));
        Kernels = new Kernels(Context);
        Stream = Context.CreateStream();
        Pool = new DevicePool(Context, MostWorkingMemory);
        F = new Layers(Kernels, Stream, Pool, packed);
    }

    public void Return(params ReadOnlySpan<DeviceBuffer> buffers) => F.Return(buffers);

    public DeviceBuffer Upload(float[] values)
    {
        DeviceBuffer buffer = F.Rent(values.Length);
        Stream.Upload<float>(values, buffer);
        return buffer;
    }

    public float[] Download(DeviceBuffer buffer, long count)
    {
        float[] values = new float[count];
        Stream.Download<float>(buffer.Slice(0, count * sizeof(float)), values);
        return values;
    }

    public void Unary(UnaryOp op, DeviceBuffer x, long count) => Kernels.Unary(Stream, op, x, x, count);

    public void Dispose()
    {
        Pool.Dispose();
        Stream.Dispose();
        Kernels.Dispose();
        Context.Dispose();
    }
}
