namespace WhatHuh.Speech;

/// <summary>The encoders' float32 layers, run on one stream with working memory from one pool. Whoever rents a buffer returns it once it's dead.</summary>
internal sealed class Layers(Kernels kernels, GpuStream stream, DevicePool pool)
{
    public DeviceBuffer Rent(long elements) => pool.Rent(elements, DType.F32);

    public void Return(params ReadOnlySpan<DeviceBuffer> buffers)
    {
        foreach (DeviceBuffer buffer in buffers)
        {
            pool.Return(buffer);
        }
    }

    /// <summary>
    /// y = alpha · x Wᵀ + bias + residual, for x [rows][inputs] and W [outputs][inputs], in a rented buffer or
    /// <paramref name="into"/>, which may be the residual.
    /// </summary>
    public DeviceBuffer Linear(DeviceBuffer x, int rows, int inputs, DeviceBuffer weight, DeviceBuffer bias, int outputs, DeviceBuffer residual = default,
        DeviceBuffer into = default, float alpha = 1)
    {
        DeviceBuffer y = into.IsNone ? Rent((long)rows * outputs) : into;
        kernels.LinearFloat(stream, x, weight, bias, residual, y, rows, inputs, outputs, alpha);
        return y;
    }
}
