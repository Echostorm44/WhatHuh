using System.Runtime.InteropServices;

namespace WhatHuh.Speech;

/// <summary>
/// Canary's language model, a Qwen3 1.7B: layers of RMS norm, grouped-query attention with rotary positions and a gated
/// MLP. It reads the prompt at once, then writes a token at a time, each the likeliest.
/// </summary>
internal sealed class LanguageModel : IDisposable
{
    private const int HeadWidth = Kernels.HeadWidth;
    private const float Epsilon = 1e-6f;
    private const double RopeBase = 1_000_000;

    private readonly Gpu g;
    private readonly DeviceMemory memory;
    private readonly Dictionary<string, DeviceBuffer> weights = [];
    private readonly int layers, heads, keyHeads, inner, vocabulary;

    public int Width { get; }

    public LanguageModel(Gpu g, ModelFile file)
    {
        this.g = g;
        const string prefix = "model.";
        ModelFile.Entry[] entries = [.. file.Entries.Values.Where(e => e.Name.StartsWith(prefix))];
        static long Padded(long bytes) => (bytes + 255) / 256 * 256;
        memory = g.Context.Allocate(entries.Sum(e => Padded(e.Bytes)));
        long at = 0;
        foreach (ModelFile.Entry e in entries)
        {
            DeviceBuffer buffer = memory.Buffer.Slice(at, e.Bytes);
            g.Stream.Upload<byte>(file.ReadBytes(e.Name), buffer);
            weights[e.Name[prefix.Length..]] = buffer;
            at += Padded(e.Bytes);
        }
        g.Stream.Synchronize();

        int Rows(string name) => (int)file.Entries[prefix + name].Shape[0];
        vocabulary = Rows("embed_tokens.weight");
        Width = (int)file.Entries[prefix + "embed_tokens.weight"].Shape[1];
        heads = Rows("layers.0.self_attn.q_proj.weight") / HeadWidth;
        keyHeads = Rows("layers.0.self_attn.k_proj.weight") / HeadWidth;
        inner = Rows("layers.0.mlp.gate_proj.weight");
        while (weights.ContainsKey($"layers.{layers}.input_layernorm.weight"))
        {
            layers++;
        }
    }

    public void Embed(DeviceBuffer tokens, int count, DeviceBuffer into) =>
        g.Kernels.Embed(g.Stream, weights["embed_tokens.weight"], vocabulary, tokens, into, count, Width);

    /// <summary>The answer to a prompt already embedded, x [length][Width], and whether it was cut short for repeating itself.</summary>
    public (List<int> Tokens, bool Stuck) Generate(DeviceBuffer x, int length, int maxTokens, CancellationToken cancel)
    {
        int capacity = length + maxTokens + 1;
        var keys = new DeviceBuffer[layers];
        var values = new DeviceBuffer[layers];
        for (int layer = 0; layer < layers; layer++)
        {
            keys[layer] = g.RentBf16((long)capacity * keyHeads * HeadWidth);
            values[layer] = g.RentBf16((long)capacity * keyHeads * HeadWidth);
        }
        DeviceBuffer angles = g.Pool.Rent((long)capacity * HeadWidth, DType.F32);
        DeviceBuffer normed = g.RentBf16(Width), logits = g.RentBf16(vocabulary), one = g.RentBf16(Width);
        DeviceBuffer chosen = g.Pool.Rent(maxTokens + 1L, DType.I32);
        using var picked = new PinnedBuffer(g.Context, sizeof(int));
        using var pickedReady = new GpuEvent(g.Context);
        picked.Span.Clear();
        GpuGraph? pass = null;
        var answer = new List<int>();
        try
        {
            g.Stream.Upload<float>(Angles(capacity), angles);
            DeviceBuffer AnglesAt(int position, int count) => angles.Slice((long)position * HeadWidth * sizeof(float), (long)count * HeadWidth * sizeof(float));
            Run(x, length, AnglesAt(0, length), keys, values, 0);

            // Tokens are chosen on the GPU and fed straight back in: each token's pass is queued before the token is read
            // here, so the GPU never waits. The pass queued after the last token is simply not used.
            DeviceBuffer last = x.Slice((long)(length - 1) * Width * sizeof(ushort), (long)Width * sizeof(ushort));
            for (int step = 0; ; step++)
            {
                g.Kernels.RmsNorm(g.Stream, last, weights["norm.weight"], normed, 1, Width, Epsilon);
                // The token embeddings are the output layer too.
                g.Kernels.MultiplyRow(g.Stream, normed, Width, [new(weights["embed_tokens.weight"], logits, vocabulary)]);
                g.Kernels.PickToken(g.Stream, logits, vocabulary, chosen, step, picked);
                pickedReady.Record(g.Stream);

                // A pass is a few hundred small launches, so they go as one graph, updated in place for each token.
                int at = step;
                void Pass()
                {
                    Embed(chosen.Slice(at * sizeof(int), sizeof(int)), 1, one);
                    Run(one, 1, AnglesAt(length + at, 1), keys, values, length + at);
                }
                if (pass is null)
                {
                    pass = GpuGraph.Capture(g.Context, g.Stream, Pass);
                }
                else
                {
                    pass.Recapture(g.Context, g.Stream, Pass);
                }
                pass.Launch(g.Stream);
                last = one;

                pickedReady.Wait();
                int next = MemoryMarshal.Read<int>(picked.Span);
                if (next is QwenTokenizer.ImEnd or QwenTokenizer.EndOfText || answer.Count >= maxTokens)
                {
                    return (answer, false);
                }
                cancel.ThrowIfCancellationRequested();
                answer.Add(next);
                if (IsStuck(answer))
                {
                    return (answer, true);
                }
            }
        }
        finally
        {
            g.Stream.Synchronize();
            pass?.Dispose();
            g.Return(normed, logits, one, angles, chosen);
            g.Return(keys);
            g.Return(values);
        }
    }

    // Whether the last tokens are one phrase over and over. Nothing stops the model once it starts.
    private static bool IsStuck(List<int> tokens)
    {
        const int longestPhrase = 12, fewestTokens = 32, fewestTimes = 4;
        ReadOnlySpan<int> all = CollectionsMarshal.AsSpan(tokens);
        for (int phrase = 1; phrase <= longestPhrase; phrase++)
        {
            int repeated = Math.Max(fewestTokens, phrase * fewestTimes) - phrase;
            if (all.Length >= repeated + phrase && all[^repeated..].SequenceEqual(all[^(repeated + phrase)..^phrase]))
            {
                return true;
            }
        }
        return false;
    }

    // Every layer over x [length][Width], in place. This run's keys and values join the cache after the ones already there.
    private void Run(DeviceBuffer x, int length, DeviceBuffer angles, DeviceBuffer[] keys, DeviceBuffer[] values, int past)
    {
        Kernels kernels = g.Kernels;
        GpuStream stream = g.Stream;
        int queryWidth = heads * HeadWidth, keyWidth = keyHeads * HeadWidth;
        bool single = length == 1;
        if (past > 0 && !single)
        {
            throw new ArgumentException("Only one token at a time follows tokens already run.");
        }
        DeviceBuffer h = g.RentBf16((long)length * Width), gate = g.RentBf16((long)length * inner);
        DeviceBuffer q = g.RentBf16((long)length * queryWidth), attended = g.RentBf16((long)length * queryWidth);
        long before = (long)past * keyWidth * sizeof(ushort), added = (long)length * keyWidth * sizeof(ushort);
        for (int layer = 0; layer < layers; layer++)
        {
            DeviceBuffer Weight(string name) => weights[$"layers.{layer}.{name}.weight"];
            DeviceBuffer qWeight = Weight("self_attn.q_proj"), kWeight = Weight("self_attn.k_proj"), vWeight = Weight("self_attn.v_proj"), oWeight = Weight("self_attn.o_proj");
            DeviceBuffer gateWeight = Weight("mlp.gate_proj"), upWeight = Weight("mlp.up_proj"), downWeight = Weight("mlp.down_proj");
            DeviceBuffer k = keys[layer].Slice(before, added), v = values[layer].Slice(before, added);

            kernels.RmsNorm(stream, x, Weight("input_layernorm"), h, length, Width, Epsilon);
            if (single)
            {
                kernels.MultiplyRow(stream, h, Width, [new(qWeight, q, queryWidth), new(kWeight, k, keyWidth), new(vWeight, v, keyWidth)]);
            }
            else
            {
                kernels.Linear(stream, h, qWeight, q, length, Width, queryWidth);
                kernels.Linear(stream, h, kWeight, k, length, Width, keyWidth);
                kernels.Linear(stream, h, vWeight, v, length, Width, keyWidth);
            }
            kernels.HeadNormRope(stream, q, heads, k, keyHeads, length, Weight("self_attn.q_norm"), Weight("self_attn.k_norm"), angles, Epsilon);
            if (single)
            {
                kernels.AttentionRow(stream, q, keys[layer], values[layer], attended, past + 1, heads, keyHeads, g.Pool);
                kernels.MultiplyRow(stream, attended, queryWidth, [new(oWeight, x, Width)], residual: x);
            }
            else
            {
                kernels.Attention(stream, q, k, v, attended, length, heads, keyHeads);
                kernels.Linear(stream, attended, oWeight, x, length, queryWidth, Width, residual: x);
            }

            kernels.RmsNorm(stream, x, Weight("post_attention_layernorm"), h, length, Width, Epsilon);
            if (single)
            {
                kernels.MultiplyRow(stream, h, Width, [new(gateWeight, gate, inner), new(upWeight, DeviceBuffer.None, inner)], gated: true);
                kernels.MultiplyRow(stream, gate, inner, [new(downWeight, x, Width)], residual: x);
            }
            else
            {
                long count = (long)length * inner;
                kernels.Linear(stream, h, gateWeight, gate, length, Width, inner);
                DeviceBuffer up = g.RentBf16(count);
                kernels.Linear(stream, h, upWeight, up, length, Width, inner);
                kernels.Unary(stream, UnaryOp.Silu, gate, DType.BF16, gate, DType.BF16, count);
                kernels.Multiply(stream, gate, up, count);
                kernels.Linear(stream, gate, downWeight, x, length, inner, Width, residual: x);
                g.Return(up);
            }
        }
        g.Return(h, gate, q, attended);
    }

    // Rotary angles [position][pairs][cos, sin].
    private static float[] Angles(int positions)
    {
        float[] table = new float[positions * HeadWidth];
        for (int t = 0; t < positions; t++)
        {
            for (int p = 0; p < HeadWidth / 2; p++)
            {
                double angle = t / Math.Pow(RopeBase, 2.0 * p / HeadWidth);
                table[t * HeadWidth + 2 * p] = (float)Math.Cos(angle);
                table[t * HeadWidth + 2 * p + 1] = (float)Math.Sin(angle);
            }
        }
        return table;
    }

    public void Dispose() => memory.Dispose();
}
