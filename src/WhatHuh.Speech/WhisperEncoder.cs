namespace WhatHuh.Speech;

/// <summary>Whisper's ears: two convolutions over the spectrogram, then transformer layers. They always hear 30 seconds.</summary>
internal sealed class WhisperEncoder : IDisposable
{
    /// <summary>Spectrogram frames in 30 seconds, and the rows they become.</summary>
    public const int Frames = 3000, Rows = 1500;

    public const int HeadWidth = 64;

    private readonly Gpu g;
    private readonly WhisperWeights w;
    private readonly int width, layers;

    public int Bands { get; }

    public WhisperEncoder(Gpu g, ModelFile file)
    {
        this.g = g;
        long[] shape = file.Entries["model.encoder.conv1.weight"].Shape;
        (width, Bands) = ((int)shape[0], (int)shape[1]);
        layers = CountLayers(file, "model.encoder.");
        w = new WhisperWeights(g, file, "model.encoder.");
    }

    public static int CountLayers(ModelFile file, string prefix) => Enumerable.Range(0, 100).First(i => !file.Entries.ContainsKey($"{prefix}layers.{i}.fc1.weight"));

    /// <summary>What was heard, [<see cref="Rows"/>][width], in a buffer from the pool.</summary>
    /// <param name="mel">The spectrogram, [<see cref="Frames"/>][<see cref="Bands"/>].</param>
    public DeviceBuffer Hear(float[] mel)
    {
        DeviceBuffer sound = g.Upload(mel);
        DeviceBuffer first = Convolve(sound, Frames, Bands, 1, "conv1");
        DeviceBuffer second = Convolve(first, Frames, width, 2, "conv2");
        DeviceBuffer x = g.F.Rent((long)Rows * width), h = g.F.Rent((long)Rows * width), y = g.F.Rent((long)Rows * width);
        g.Kernels.Add(g.Stream, second, w["embed_positions.weight"], x, (long)Rows * width);
        g.Return(sound, first, second);
        for (int i = 0; i < layers; i++)
        {
            string at = $"layers.{i}.", a = at + "self_attn.";
            g.Kernels.LayerNorm(g.Stream, x, w[at + "self_attn_layer_norm.weight"], w[at + "self_attn_layer_norm.bias"], h, Rows, width);
            DeviceBuffer q = g.F.Narrow(g.F.Linear(h, Rows, width, w[a + "q_proj.weight"], w[a + "q_proj.bias"], width), (long)Rows * width);
            DeviceBuffer k = g.F.Narrow(g.F.Linear(h, Rows, width, w[a + "k_proj.weight"], DeviceBuffer.None, width), (long)Rows * width);
            DeviceBuffer v = g.F.Narrow(g.F.Linear(h, Rows, width, w[a + "v_proj.weight"], w[a + "v_proj.bias"], width), (long)Rows * width);
            g.Kernels.AttendHeard(g.Stream, q, k, v, y, Rows, Rows, width / HeadWidth);
            g.F.Linear(y, Rows, width, w[a + "out_proj.weight"], w[a + "out_proj.bias"], width, residual: x, into: x);
            g.Return(q, k, v);

            g.Kernels.LayerNorm(g.Stream, x, w[at + "final_layer_norm.weight"], w[at + "final_layer_norm.bias"], h, Rows, width);
            DeviceBuffer inner = g.F.Linear(h, Rows, width, w[at + "fc1.weight"], w[at + "fc1.bias"], 4 * width);
            g.Unary(UnaryOp.Gelu, inner, (long)Rows * 4 * width);
            g.F.Linear(inner, Rows, 4 * width, w[at + "fc2.weight"], w[at + "fc2.bias"], width, residual: x, into: x);
            g.Return(inner);
        }
        g.Kernels.LayerNorm(g.Stream, x, w["layer_norm.weight"], w["layer_norm.bias"], h, Rows, width);
        g.Return(x, y);
        return h;
    }

    private DeviceBuffer Convolve(DeviceBuffer x, int rows, int channels, int stride, string name)
    {
        int made = (rows + stride - 1) / stride;
        DeviceBuffer windows = g.F.Rent((long)made * channels * 3);
        g.Kernels.Windows(g.Stream, x, windows, rows, channels, stride);
        DeviceBuffer y = g.F.Linear(windows, made, channels * 3, w[name + ".weight"], w[name + ".bias"], width);
        g.Unary(UnaryOp.Gelu, y, (long)made * width);
        g.Return(windows);
        return y;
    }

    public void Dispose() => w.Dispose();
}
