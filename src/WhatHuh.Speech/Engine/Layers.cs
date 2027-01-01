namespace WhatHuh.Speech;

/// <summary>The models' float32 layers, run on one stream with working memory from one pool. Whoever rents a buffer returns it once it's dead.</summary>
/// <param name="packed">What the large weights are stored as.</param>
internal sealed class Layers(Kernels kernels, GpuStream stream, DevicePool pool, DType packed)
{
    public DeviceBuffer Rent(long elements) => pool.Rent(elements, DType.F32);

    public void Return(params ReadOnlySpan<DeviceBuffer> buffers)
    {
        foreach (DeviceBuffer buffer in buffers)
        {
            pool.Return(buffer);
        }
    }

    /// <summary>The same values as float16, in another buffer. This one goes back.</summary>
    public DeviceBuffer Narrow(DeviceBuffer x, long count)
    {
        DeviceBuffer y = pool.Rent(count, DType.F16);
        kernels.Narrow(stream, x, y, count);
        Return(x);
        return y;
    }

    /// <summary>
    /// y = alpha · x Wᵀ + bias + residual, for x [rows][inputs] and W [outputs][inputs], in a rented buffer or
    /// <paramref name="into"/>, which may be the residual.
    /// </summary>
    public DeviceBuffer Linear(DeviceBuffer x, int rows, int inputs, DeviceBuffer weight, DeviceBuffer bias, int outputs, DeviceBuffer residual = default,
        DeviceBuffer into = default, float alpha = 1)
    {
        DeviceBuffer y = into.IsNone ? Rent((long)rows * outputs) : into;
        kernels.LinearFloat(stream, x, weight, bias, residual, y, rows, inputs, outputs, alpha, packed);
        return y;
    }
}
