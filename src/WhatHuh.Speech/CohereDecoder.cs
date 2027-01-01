namespace WhatHuh.Speech;

/// <summary>Cohere Transcribe's writer: 8 layers that read what was heard and write it out a token at a time.</summary>
internal sealed class CohereDecoder : IDisposable
{
    private const int Width = 1024, Layers = 8, Heads = 8, KeyHeads = 4, HeadWidth = 128, Inner = 3072;
    private const float Epsilon = CohereEncoder.Epsilon;

    private readonly Gpu g;
    private readonly EncoderWeights w;
    private readonly float[] embeddings;
    private readonly int vocabulary;

    public CohereDecoder(Gpu g, ModelFile file)
    {
        this.g = g;
        Dictionary<string, float[]> host = EncoderWeights.Read(file, "transf_decoder._decoder.");
        embeddings = host["embedding.token_embedding.weight"];
        vocabulary = embeddings.Length / Width;
        w = new EncoderWeights(g, host);
    }

    /// <summary>A clip being written out, as several texts at once.</summary>
    public sealed class Session(CohereDecoder decoder, CohereEncoder.Heard heard, int texts, int capacity) : IDisposable
    {
        private const int KeyWidth = KeyHeads * HeadWidth;

        private readonly DeviceBuffer[] keys = new DeviceBuffer[Layers], values = new DeviceBuffer[Layers];
        private readonly DeviceBuffer[] heardKeys = new DeviceBuffer[Layers], heardValues = new DeviceBuffer[Layers];
        private bool started;

        /// <summary>How many tokens each text has.</summary>
        public int Length { get; private set; }

        private void Start()
        {
            Gpu g = decoder.g;
            EncoderWeights w = decoder.w;
            DeviceBuffer bridged = g.F.Linear(heard.Rows, heard.Count, CohereEncoder.Width, w["encoder_bridge.weight"], DeviceBuffer.None, Width);
            for (int i = 0; i < Layers; i++)
            {
                string a = $"layers.{i}.cross_attention.";
                heardKeys[i] = g.F.Linear(bridged, heard.Count, Width, w[a + "k_proj.weight"], DeviceBuffer.None, Width);
                heardValues[i] = g.F.Linear(bridged, heard.Count, Width, w[a + "v_proj.weight"], DeviceBuffer.None, Width);
                g.Kernels.NormAndTurn(g.Stream, heardKeys[i], heard.Count, Heads, HeadWidth, w[a + "k_norm.weight"], DeviceBuffer.None, Epsilon);
                keys[i] = g.F.Rent((long)capacity * texts * KeyWidth);
                values[i] = g.F.Rent((long)capacity * texts * KeyWidth);
            }
            g.Return(bridged);
            started = true;
        }

        /// <summary>Makes each text a copy of another.</summary>
        public void Rearrange(int[] from)
        {
            if (Length == 0 || from.Select((f, i) => f == i).All(same => same))
            {
                return;
            }
            Gpu g = decoder.g;
            DeviceBuffer order = g.Pool.Rent(texts, DType.I32);
            g.Stream.Upload<int>(from, order);
            foreach (DeviceBuffer[] cache in (DeviceBuffer[][])[keys, values])
            {
                for (int i = 0; i < Layers; i++)
                {
                    DeviceBuffer moved = g.F.Rent((long)capacity * texts * KeyWidth);
                    g.Kernels.PickColumns(g.Stream, cache[i], order, moved, Length, texts, KeyWidth);
                    g.Return(cache[i]);
                    cache[i] = moved;
                }
            }
            g.Return(order);
        }

        /// <summary>
        /// Reads more tokens of every text, [token][text], and gives the log probability of every possible next one, [token][text][vocabulary],
        /// or only after the last, [text][vocabulary].
        /// </summary>
        public float[] Read(ReadOnlySpan<int> tokens, bool lastOnly = true)
        {
            if (!started)
            {
                Start();
            }
            int rows = tokens.Length, added = rows / texts;
            if (rows % texts != 0 || Length + added > capacity)
            {
                throw new ArgumentException("Those tokens don't fit.");
            }
            Gpu g = decoder.g;
            EncoderWeights w = decoder.w;
            float[] input = new float[rows * Width], turns = new float[rows * HeadWidth], perToken = CohereEncoder.Angles(Length, added, HeadWidth);
            for (int i = 0; i < rows; i++)
            {
                decoder.embeddings.AsSpan(tokens[i] * Width, Width).CopyTo(input.AsSpan(i * Width));
                perToken.AsSpan(i / texts * HeadWidth, HeadWidth).CopyTo(turns.AsSpan(i * HeadWidth));
            }
            DeviceBuffer x = g.Upload(input), h = g.F.Rent((long)rows * Width), y = g.F.Rent((long)rows * Width), angles = g.Upload(turns);
            long before = (long)Length * texts * KeyWidth * sizeof(float), bytes = (long)rows * KeyWidth * sizeof(float);
            int all = (Length + added) * texts;
            for (int i = 0; i < Layers; i++)
            {
                string at = $"layers.{i}.", a = at + "self_attention.", c = at + "cross_attention.", f = at + "ffn.";
                g.Kernels.RmsNormFloat(g.Stream, x, w[at + "self_norm.weight"], h, rows, Width, Epsilon);
                DeviceBuffer q = g.F.Linear(h, rows, Width, w[a + "q_proj.weight"], DeviceBuffer.None, Width);
                DeviceBuffer k = keys[i].Slice(before, bytes);
                g.F.Linear(h, rows, Width, w[a + "k_proj.weight"], DeviceBuffer.None, KeyWidth, into: k);
                g.F.Linear(h, rows, Width, w[a + "v_proj.weight"], DeviceBuffer.None, KeyWidth, into: values[i].Slice(before, bytes));
                g.Kernels.NormAndTurn(g.Stream, q, rows, Heads, HeadWidth, w[a + "q_norm.weight"], angles, Epsilon);
                g.Kernels.NormAndTurn(g.Stream, k, rows, KeyHeads, HeadWidth, w[a + "k_norm.weight"], angles, Epsilon);
                g.Kernels.AttendFloat(g.Stream, q, keys[i], values[i], y, rows, all, Heads, KeyHeads, HeadWidth, texts);
                g.F.Linear(y, rows, Width, w[a + "o_proj.weight"], DeviceBuffer.None, Width, residual: x, into: x);

                g.Kernels.RmsNormFloat(g.Stream, x, w[at + "cross_norm.weight"], h, rows, Width, Epsilon);
                g.F.Linear(h, rows, Width, w[c + "q_proj.weight"], DeviceBuffer.None, Width, into: q);
                g.Kernels.NormAndTurn(g.Stream, q, rows, Heads, HeadWidth, w[c + "q_norm.weight"], DeviceBuffer.None, Epsilon);
                g.Kernels.AttendFloat(g.Stream, q, heardKeys[i], heardValues[i], y, rows, heard.Count, Heads, Heads, HeadWidth);
                g.F.Linear(y, rows, Width, w[c + "o_proj.weight"], DeviceBuffer.None, Width, residual: x, into: x);

                g.Kernels.RmsNormFloat(g.Stream, x, w[at + "ffn_norm.weight"], h, rows, Width, Epsilon);
                DeviceBuffer gate = g.F.Linear(h, rows, Width, w[f + "gate_proj.weight"], DeviceBuffer.None, Inner);
                DeviceBuffer up = g.F.Linear(h, rows, Width, w[f + "up_proj.weight"], DeviceBuffer.None, Inner);
                g.Kernels.GateFloat(g.Stream, gate, up, (long)rows * Inner);
                g.F.Linear(gate, rows, Inner, w[f + "down_proj.weight"], DeviceBuffer.None, Width, residual: x, into: x);
                g.Return(q, gate, up);
            }
            Length += added;

            int wanted = lastOnly ? texts : rows, vocabulary = decoder.vocabulary;
            g.Kernels.RmsNormFloat(g.Stream, x.Slice((long)(rows - wanted) * Width * sizeof(float), (long)wanted * Width * sizeof(float)), w["final_norm.weight"], h, wanted, Width, Epsilon);
            // The token embeddings are the output layer too.
            DeviceBuffer logits = g.F.Linear(h, wanted, Width, w["embedding.token_embedding.weight"], DeviceBuffer.None, vocabulary);
            float[] result = g.Download(logits, (long)wanted * vocabulary);
            g.Return(x, h, y, angles, logits);
            Parallel.For(0, wanted, i => ToLogProbabilities(result.AsSpan(i * vocabulary, vocabulary)));
            return result;
        }

        public void Dispose()
        {
            if (started)
            {
                decoder.g.Stream.Synchronize();
                decoder.g.Return(keys);
                decoder.g.Return(values);
                decoder.g.Return(heardKeys);
                decoder.g.Return(heardValues);
            }
        }
    }

    internal static void ToLogProbabilities(Span<float> row)
    {
        float most = float.NegativeInfinity;
        foreach (float v in row)
        {
            most = Math.Max(most, v);
        }
        double sum = 0;
        foreach (float v in row)
        {
            sum += Math.Exp(v - most);
        }
        float total = most + (float)Math.Log(sum);
        for (int i = 0; i < row.Length; i++)
        {
            row[i] -= total;
        }
    }

    public void Dispose() => w.Dispose();
}
