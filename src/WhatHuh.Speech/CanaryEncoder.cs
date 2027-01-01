namespace WhatHuh.Speech;

/// <summary>Canary's ears: 32 conformer layers over an eighth of the spectrogram's frames, then a projection into the language model's space.</summary>
internal sealed class CanaryEncoder : IDisposable
{
    private const int Layers = 32;

    private readonly Gpu g;
    private readonly EncoderWeights w;
    private readonly Conformer conformer;
    private readonly float[] bank;

    public CanaryEncoder(Gpu g, ModelFile file)
    {
        this.g = g;
        Dictionary<string, float[]> host = EncoderWeights.Read(file, "ears.");
        bank = host["preprocessor.featurizer.fb"];
        host.Remove("preprocessor.featurizer.fb");
        for (int i = 0; i < Layers; i++)
        {
            string at = $"encoder.layers.{i}.";
            EncoderWeights.FoldBatchNorm(host, at + "conv.depthwise_conv", at + "conv.batch_norm");
            EncoderWeights.Halve(host[at + "feed_forward1.linear2.bias"]);
            EncoderWeights.Halve(host[at + "feed_forward2.linear2.bias"]);
        }
        w = new EncoderWeights(g, host);
        conformer = new Conformer(g, w, nemo: true);
    }

    /// <summary>What was said, as [tokens][2048] float32 rows for the language model.</summary>
    public DeviceBuffer Hear(float[] samples, out int tokens)
    {
        float[] mel = Mel.Nemo(samples, bank, out int height);
        int width = 128;
        DeviceBuffer x = g.Upload(mel);
        const string pre = "encoder.pre_encode.";
        for (int stage = 0; stage < 3; stage++)
        {
            int h2 = (height - 1) / 2 + 1, w2 = (width - 1) / 2 + 1;
            DeviceBuffer y = g.F.Rent((long)h2 * w2 * 256);
            if (stage == 0)
            {
                g.Kernels.Halve(g.Stream, x, w[pre + "conv.0.weight"], w[pre + "conv.0.bias"], y, height, width, 1, 256);
            }
            else
            {
                DeviceBuffer deep = g.F.Rent((long)h2 * w2 * 256);
                int at = stage * 3 - 1;
                g.Kernels.DepthwiseConv(g.Stream, x, w[$"{pre}conv.{at}.weight"], w[$"{pre}conv.{at}.bias"], deep, height, width, 256, 3, 3, 2);
                g.F.Linear(deep, h2 * w2, 256, w[$"{pre}conv.{at + 1}.weight"], w[$"{pre}conv.{at + 1}.bias"], 256, into: y);
                g.F.Return(deep);
            }
            g.Unary(UnaryOp.Relu, y, (long)h2 * w2 * 256);
            g.F.Return(x);
            (x, height, width) = (y, h2, w2);
        }
        tokens = height;
        DeviceBuffer flat = g.F.Rent((long)tokens * 4096);
        g.Kernels.Transpose(g.Stream, x, flat, tokens, 16, 256);
        g.F.Return(x);
        x = g.F.Linear(flat, tokens, 4096, w[pre + "out.weight"], w[pre + "out.bias"], 1024);
        g.F.Return(flat);

        float[] table = new float[(2 * tokens - 1) * 1024];
        for (int r = 0; r < 2 * tokens - 1; r++)
            for (int p = 0; p < 512; p++)
            {
                double angle = (tokens - 1 - r) * Math.Exp(-Math.Log(10000) * 2 * p / 1024);
                table[r * 1024 + 2 * p] = (float)Math.Sin(angle);
                table[r * 1024 + 2 * p + 1] = (float)Math.Cos(angle);
            }
        DeviceBuffer sinusoids = g.Upload(table);
        for (int i = 0; i < Layers; i++) conformer.Layer(x, tokens, $"encoder.layers.{i}.", sinusoids);
        DeviceBuffer heard = g.F.Linear(x, tokens, 1024, w["proj.weight"], w["proj.bias"], 2048);
        g.F.Return(x, sinusoids);
        return heard;
    }

    public void Dispose() => w.Dispose();
}
