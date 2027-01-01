namespace WhatHuh.Speech;

/// <summary>
/// Cohere Transcribe's ears: 48 conformer layers over an eighth of the spectrogram's frames, with rotary positions, gated
/// feed-forwards and RMS norms. Two of the layers also feed the heads that time the words (see <see cref="CohereTimer"/>).
/// </summary>
internal sealed class CohereEncoder : IDisposable
{
    public const int Width = 1280, FramesPerRow = 8, MelBands = 128;
    private const int Layers = 48, Heads = 8, HeadWidth = Width / Heads, Inner = 3840, Taps = 9;
    internal const float Epsilon = 2.44140625e-10f;

    private readonly Gpu g;
    private readonly EncoderWeights w;
    private readonly float[] bank = Mel.SlaneyBank(MelBands);

    /// <summary>A clip as heard, in buffers from the pool.</summary>
    /// <param name="Rows">What was heard, [Count][Width].</param>
    /// <param name="Order">The state the words' order is read from.</param>
    /// <param name="Edges">The state the words' edges are read from.</param>
    public sealed record Heard(DeviceBuffer Rows, int Count, DeviceBuffer Order, DeviceBuffer Edges, float[] Mel, int MelFrames);

    public CohereEncoder(Gpu g, ModelFile file)
    {
        this.g = g;
        Dictionary<string, float[]> host = EncoderWeights.Read(file, "encoder.");
        for (int i = 0; i < Layers; i++)
        {
            string at = $"layers.{i}.";
            EncoderWeights.FoldBatchNorm(host, at + "conv.depthwise_conv", at + "conv.batch_norm");
            EncoderWeights.Halve(host[at + "feed_forward1.down_proj.bias"]);
            EncoderWeights.Halve(host[at + "feed_forward2.down_proj.bias"]);
        }
        w = new EncoderWeights(g, host);
    }

    public Heard Hear(float[] samples)
    {
        float[] mel = Mel.Nemo(samples, bank, out int melFrames);
        DeviceBuffer x = Shrink(mel, melFrames, out int rows);
        DeviceBuffer angles = g.Upload(Angles(0, rows, HeadWidth));
        DeviceBuffer order = default, edges = default;
        for (int i = 0; i < Layers; i++)
        {
            Layer(x, rows, $"layers.{i}.", angles);
            if (i == CohereTimer.OrderLayer)
            {
                order = Copy(x, rows);
            }
            if (i == CohereTimer.EdgeLayer)
            {
                edges = Copy(x, rows);
            }
        }
        DeviceBuffer heard = g.F.Rent((long)rows * Width);
        g.Kernels.RmsNormFloat(g.Stream, x, w["final_norm.weight"], heard, rows, Width, Epsilon);
        g.Return(x, angles);
        return new Heard(heard, rows, order, edges, mel, melFrames);
    }

    public void Return(Heard heard) => g.Return(heard.Rows, heard.Order, heard.Edges);

    /// <summary>Rotary angles, [position][cosines, then sines].</summary>
    public static float[] Angles(int first, int count, int width)
    {
        float[] table = new float[count * width];
        for (int t = 0; t < count; t++)
        {
            for (int p = 0; p < width / 2; p++)
            {
                double angle = (first + t) / Math.Pow(10000, 2.0 * p / width);
                table[t * width + p] = (float)Math.Cos(angle);
                table[t * width + width / 2 + p] = (float)Math.Sin(angle);
            }
        }
        return table;
    }

    private DeviceBuffer Copy(DeviceBuffer x, int rows)
    {
        DeviceBuffer copy = g.F.Rent((long)rows * Width);
        g.Kernels.Unary(g.Stream, UnaryOp.Copy, x, DType.F32, copy, DType.F32, (long)rows * Width);
        return copy;
    }

    // Three convolutions, each halving both ways.
    private DeviceBuffer Shrink(float[] mel, int height, out int rows)
    {
        const int channels = 256;
        int width = MelBands;
        DeviceBuffer x = g.Upload(mel);
        for (int stage = 0; stage < 3; stage++)
        {
            int h2 = (height - 1) / 2 + 1, w2 = (width - 1) / 2 + 1;
            DeviceBuffer y = g.F.Rent((long)h2 * w2 * channels);
            if (stage == 0)
            {
                g.Kernels.Halve(g.Stream, x, w["pre_encode.conv.0.weight"], w["pre_encode.conv.0.bias"], y, height, width, 1, channels);
            }
            else
            {
                DeviceBuffer deep = g.F.Rent((long)h2 * w2 * channels);
                string depth = $"pre_encode.conv.{stage * 3 - 1}", point = $"pre_encode.conv.{stage * 3}";
                g.Kernels.DepthwiseConv(g.Stream, x, w[depth + ".weight"], w[depth + ".bias"], deep, height, width, channels, 3, 3, 2);
                g.F.Linear(deep, h2 * w2, channels, w[point + ".weight"], w[point + ".bias"], channels, into: y);
                g.Return(deep);
            }
            g.Unary(UnaryOp.Silu, y, (long)h2 * w2 * channels);
            g.Return(x);
            (x, height, width) = (y, h2, w2);
        }
        rows = height;
        DeviceBuffer flat = g.F.Rent((long)rows * width * channels);
        g.Kernels.Transpose(g.Stream, x, flat, rows, width, channels);
        DeviceBuffer shrunk = g.F.Linear(flat, rows, width * channels, w["pre_encode.out.weight"], w["pre_encode.out.bias"], Width);
        g.Return(x, flat);
        return shrunk;
    }

    private void Feed(DeviceBuffer x, DeviceBuffer h, int rows, string norm, string feed)
    {
        g.Kernels.RmsNormFloat(g.Stream, x, w[norm + ".weight"], h, rows, Width, Epsilon);
        DeviceBuffer gate = g.F.Linear(h, rows, Width, w[feed + ".gate_proj.weight"], w[feed + ".gate_proj.bias"], Inner);
        DeviceBuffer up = g.F.Linear(h, rows, Width, w[feed + ".up_proj.weight"], w[feed + ".up_proj.bias"], Inner);
        g.Kernels.GateFloat(g.Stream, gate, up, (long)rows * Inner);
        g.F.Linear(gate, rows, Inner, w[feed + ".down_proj.weight"], w[feed + ".down_proj.bias"], Width, residual: x, into: x, alpha: 0.5f); // bias halved at load
        g.Return(gate, up);
    }

    private void Layer(DeviceBuffer x, int rows, string at, DeviceBuffer angles)
    {
        DeviceBuffer h = g.F.Rent((long)rows * Width), y = g.F.Rent((long)rows * Width);
        Feed(x, h, rows, at + "norm_feed_forward1", at + "feed_forward1");

        string a = at + "self_attn.";
        g.Kernels.RmsNormFloat(g.Stream, x, w[at + "norm_self_att.weight"], h, rows, Width, Epsilon);
        DeviceBuffer q = g.F.Linear(h, rows, Width, w[a + "linear_q.weight"], DeviceBuffer.None, Width);
        DeviceBuffer k = g.F.Linear(h, rows, Width, w[a + "linear_k.weight"], DeviceBuffer.None, Width);
        DeviceBuffer v = g.F.Linear(h, rows, Width, w[a + "linear_v.weight"], DeviceBuffer.None, Width);
        g.Kernels.NormAndTurn(g.Stream, q, rows, Heads, HeadWidth, w[a + "q_norm.weight"], angles, Epsilon);
        g.Kernels.NormAndTurn(g.Stream, k, rows, Heads, HeadWidth, w[a + "k_norm.weight"], angles, Epsilon);
        g.Kernels.AttendFloat(g.Stream, q, k, v, y, rows, rows, Heads, Heads, HeadWidth);
        g.F.Linear(y, rows, Width, w[a + "linear_out.weight"], w[a + "linear_out.bias"], Width, residual: x, into: x);
        g.Return(q, k, v);

        string c = at + "conv.";
        g.Kernels.RmsNormFloat(g.Stream, x, w[at + "norm_conv.weight"], h, rows, Width, Epsilon);
        DeviceBuffer wide = g.F.Linear(h, rows, Width, w[c + "pointwise_conv1.weight"], w[c + "pointwise_conv1.bias"], 2 * Width);
        g.Kernels.Glu(g.Stream, wide, h, rows, Width);
        g.Kernels.DepthwiseConv(g.Stream, h, w[c + "depthwise_conv.weight"], w[c + "depthwise_conv.bias"], y, rows, 1, Width, Taps, 1, 1);
        g.Unary(UnaryOp.Silu, y, (long)rows * Width);
        g.F.Linear(y, rows, Width, w[c + "pointwise_conv2.weight"], w[c + "pointwise_conv2.bias"], Width, residual: x, into: x);
        g.Return(wide);

        Feed(x, h, rows, at + "norm_feed_forward2", at + "feed_forward2");
        g.Return(h, y);
    }

    public void Dispose() => w.Dispose();
}
