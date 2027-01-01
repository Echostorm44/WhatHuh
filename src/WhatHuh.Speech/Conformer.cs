namespace WhatHuh.Speech;

/// <summary>
/// A conformer layer: half a feed-forward, attention, a convolution, the other half. Canary's (NeMo's) attends to the whole
/// clip; Granite's to blocks of 200 frames. Their weights are named differently.
/// </summary>
internal sealed class Conformer(Gpu g, EncoderWeights w, bool nemo)
{
    private const int Width = 1024, Heads = 8, Dim = 128;
    private int Inner => nemo ? 1024 : 2048;
    private int Taps => nemo ? 9 : 15;

    private void Feed(DeviceBuffer x, DeviceBuffer h, int rows, string norm, string up, string down)
    {
        g.Norm(x, h, rows, Width, w[norm + ".weight"], w[norm + ".bias"]);
        DeviceBuffer a = g.F.Linear(h, rows, Width, w[up + ".weight"], w[up + ".bias"], 4 * Width);
        g.Unary(UnaryOp.Silu, a, (long)rows * 4 * Width);
        g.F.Linear(a, rows, 4 * Width, w[down + ".weight"], w[down + ".bias"], Width, residual: x, into: x, alpha: 0.5f); // bias halved at load
        g.F.Return(a);
    }

    public void Layer(DeviceBuffer x, int rows, string at, DeviceBuffer sinusoids)
    {
        DeviceBuffer h = g.F.Rent((long)rows * Width), y = g.F.Rent((long)rows * Width);
        if (nemo) Feed(x, h, rows, at + "norm_feed_forward1", at + "feed_forward1.linear1", at + "feed_forward1.linear2");
        else Feed(x, h, rows, at + "ff1.pre_norm", at + "ff1.up_proj", at + "ff1.down_proj");

        if (nemo)
        {
            g.Norm(x, h, rows, Width, w[at + "norm_self_att.weight"], w[at + "norm_self_att.bias"]);
            string a = at + "self_attn.";
            DeviceBuffer q = g.F.Linear(h, rows, Width, w[a + "linear_q.weight"], w[a + "linear_q.bias"], Width);
            DeviceBuffer k = g.F.Linear(h, rows, Width, w[a + "linear_k.weight"], w[a + "linear_k.bias"], Width);
            DeviceBuffer v = g.F.Linear(h, rows, Width, w[a + "linear_v.weight"], w[a + "linear_v.bias"], Width);
            DeviceBuffer p = g.F.Linear(sinusoids, 2 * rows - 1, Width, w[a + "linear_pos.weight"], DeviceBuffer.None, Width);
            // Row r of p stands for i - j = rows - 1 - r.
            g.Kernels.SpeechAttention(g.Stream, q, k, v, w[a + "pos_bias_u"], w[a + "pos_bias_v"], p, y, rows, rows, Heads, Dim, Width, Dim, rows - 1, -1);
            g.F.Linear(y, rows, Width, w[a + "linear_out.weight"], w[a + "linear_out.bias"], Width, residual: x, into: x);
            g.F.Return(q, k, v, p);
        }
        else
        {
            g.Norm(x, h, rows, Width, w[at + "attn.pre_norm.weight"], w[at + "attn.pre_norm.bias"]);
            DeviceBuffer q = g.F.Linear(h, rows, Width, w[at + "attn.to_q.weight"], DeviceBuffer.None, Width);
            DeviceBuffer k = g.F.Linear(h, rows, Width, w[at + "attn.to_k.weight"], DeviceBuffer.None, Width);
            DeviceBuffer v = g.F.Linear(h, rows, Width, w[at + "attn.to_v.weight"], DeviceBuffer.None, Width);
            g.Kernels.SpeechAttention(g.Stream, q, k, v, DeviceBuffer.None, DeviceBuffer.None, w[at + "attn.rel_pos_emb.weight"], y, rows, 200, Heads, Dim, Dim, 0, 512, 1);
            g.F.Linear(y, rows, Width, w[at + "attn.to_out.weight"], w[at + "attn.to_out.bias"], Width, residual: x, into: x);
            g.F.Return(q, k, v);
        }

        (string norm, string up, string deep, string down) = nemo
            ? (at + "norm_conv", at + "conv.pointwise_conv1", at + "conv.depthwise_conv", at + "conv.pointwise_conv2")
            : (at + "conv.norm", at + "conv.up_conv", at + "conv.depth_conv.conv", at + "conv.down_conv");
        g.Norm(x, h, rows, Width, w[norm + ".weight"], w[norm + ".bias"]);
        DeviceBuffer wide = g.F.Linear(h, rows, Width, w[up + ".weight"], w[up + ".bias"], 2 * Inner);
        DeviceBuffer c = g.F.Rent((long)rows * Inner), d = g.F.Rent((long)rows * Inner);
        g.Kernels.Glu(g.Stream, wide, c, rows, Inner);
        g.Kernels.DepthwiseConv(g.Stream, c, w[deep + ".weight"], w[deep + ".bias"], d, rows, 1, Inner, Taps, 1, 1);
        g.Unary(UnaryOp.Silu, d, (long)rows * Inner);
        g.F.Linear(d, rows, Inner, w[down + ".weight"], w[down + ".bias"], Width, residual: x, into: x);
        g.F.Return(wide, c, d);

        if (nemo) Feed(x, h, rows, at + "norm_feed_forward2", at + "feed_forward2.linear1", at + "feed_forward2.linear2");
        else Feed(x, h, rows, at + "ff2.pre_norm", at + "ff2.up_proj", at + "ff2.down_proj");
        string last = at + (nemo ? "norm_out" : "post_norm");
        g.Norm(x, h, rows, Width, w[last + ".weight"], w[last + ".bias"]);
        g.Kernels.Unary(g.Stream, UnaryOp.Copy, h, DType.F32, x, DType.F32, (long)rows * Width);
        g.F.Return(h, y);
    }
}
