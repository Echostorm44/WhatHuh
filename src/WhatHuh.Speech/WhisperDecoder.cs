namespace WhatHuh.Speech;

/// <summary>Whisper's writer: transformer layers that read what was heard and write it out a token at a time.</summary>
internal sealed class WhisperDecoder : IDisposable
{
    /// <summary>The most tokens a text and its prompt can have.</summary>
    public const int MaxTokens = 448;

    private const int HeadWidth = WhisperEncoder.HeadWidth;

    private readonly Gpu g;
    private readonly WhisperWeights w;
    private readonly int width, layers;
    private readonly Half[] embeddings;
    private readonly float[] positions;

    public int Vocabulary { get; }

    public WhisperDecoder(Gpu g, ModelFile file)
    {
        this.g = g;
        long[] shape = file.Entries["model.decoder.embed_tokens.weight"].Shape;
        (Vocabulary, width) = ((int)shape[0], (int)shape[1]);
        layers = WhisperEncoder.CountLayers(file, "model.decoder.");
        embeddings = file.ReadHalves("model.decoder.embed_tokens.weight");
        positions = Array.ConvertAll(file.ReadHalves("model.decoder.embed_positions.weight"), v => (float)v);
        w = new WhisperWeights(g, file, "model.decoder.");
    }

    /// <summary>A window of sound, ready to be written out any number of times.</summary>
    public sealed class Heard : IDisposable
    {
        private readonly Gpu g;

        internal DeviceBuffer[] Keys { get; }
        internal DeviceBuffer[] Values { get; }

        /// <param name="rows">From the encoder. They're done with after this.</param>
        public Heard(WhisperDecoder decoder, DeviceBuffer rows)
        {
            g = decoder.g;
            WhisperWeights w = decoder.w;
            (Keys, Values) = (new DeviceBuffer[decoder.layers], new DeviceBuffer[decoder.layers]);
            for (int i = 0; i < decoder.layers; i++)
            {
                string a = $"layers.{i}.encoder_attn.";
                long size = (long)WhisperEncoder.Rows * decoder.width;
                Keys[i] = g.F.Narrow(g.F.Linear(rows, WhisperEncoder.Rows, decoder.width, w[a + "k_proj.weight"], DeviceBuffer.None, decoder.width), size);
                Values[i] = g.F.Narrow(g.F.Linear(rows, WhisperEncoder.Rows, decoder.width, w[a + "v_proj.weight"], w[a + "v_proj.bias"], decoder.width), size);
            }
            g.Return(rows);
        }

        public void Dispose()
        {
            g.Stream.Synchronize();
            g.Return(Keys);
            g.Return(Values);
        }
    }

    /// <summary>A window being written out, as several texts at once.</summary>
    public sealed class Session(WhisperDecoder decoder, Heard heard, int texts) : IDisposable
    {
        private readonly Gpu g = decoder.g;
        private readonly int width = decoder.width, heads = decoder.width / HeadWidth;
        private readonly DeviceBuffer[] keys = Rent(decoder, texts), values = Rent(decoder, texts);

        /// <summary>How many tokens each text has.</summary>
        public int Length { get; private set; }

        private static DeviceBuffer[] Rent(WhisperDecoder decoder, int texts) =>
            [.. Enumerable.Range(0, decoder.layers).Select(_ => decoder.g.F.Rent((long)MaxTokens * texts * decoder.width))];

        /// <summary>Makes each text a copy of another.</summary>
        public void Rearrange(int[] from)
        {
            if (Length == 0 || from.Select((f, i) => f == i).All(same => same))
            {
                return;
            }
            DeviceBuffer order = g.Pool.Rent(texts, DType.I32);
            g.Stream.Upload<int>(from, order);
            foreach (DeviceBuffer[] cache in (DeviceBuffer[][])[keys, values])
            {
                for (int i = 0; i < cache.Length; i++)
                {
                    DeviceBuffer moved = g.F.Rent((long)MaxTokens * texts * width);
                    g.Kernels.PickColumns(g.Stream, cache[i], order, moved, Length, texts, width);
                    g.Return(cache[i]);
                    cache[i] = moved;
                }
            }
            g.Return(order);
        }

        /// <summary>Reads more tokens of every text, [token][text], and gives the logits of what comes next, [text][vocabulary].</summary>
        public float[] Read(ReadOnlySpan<int> tokens)
        {
            DeviceBuffer x = Run(tokens, [], 0, []);
            int rows = tokens.Length;
            DeviceBuffer h = g.F.Rent((long)texts * width), last = x.Slice((long)(rows - texts) * width * sizeof(float), (long)texts * width * sizeof(float));
            g.Kernels.LayerNorm(g.Stream, last, decoder.w["layer_norm.weight"], decoder.w["layer_norm.bias"], h, texts, width);
            // The token embeddings are the output layer too.
            DeviceBuffer logits = g.F.Linear(h, texts, width, decoder.w["embed_tokens.weight"], DeviceBuffer.None, decoder.Vocabulary);
            float[] result = g.Download(logits, (long)texts * decoder.Vocabulary);
            g.Return(x, h, logits);
            return result;
        }

        /// <summary>Reads the tokens of a whole text, and gives how much each token looks at each of the first rows that were heard, [head][token][row], before the softmax.</summary>
        public float[][] Follow(ReadOnlySpan<int> tokens, IReadOnlyList<(int Layer, int Head)> watched, int heardRows)
        {
            var scores = new DeviceBuffer[watched.Count];
            long size = (long)tokens.Length * heardRows;
            for (int i = 0; i < scores.Length; i++)
            {
                scores[i] = g.F.Rent(size);
            }
            g.Return(Run(tokens, watched, heardRows, scores));
            float[][] result = [.. scores.Select(s => g.Download(s, size))];
            g.Return(scores);
            return result;
        }

        private DeviceBuffer Run(ReadOnlySpan<int> tokens, IReadOnlyList<(int Layer, int Head)> watched, int heardRows, DeviceBuffer[] scores)
        {
            int rows = tokens.Length, added = rows / texts;
            if (rows % texts != 0 || Length + added > MaxTokens)
            {
                throw new ArgumentException("Those tokens don't fit.");
            }
            WhisperWeights w = decoder.w;
            float[] input = new float[rows * width];
            for (int i = 0; i < rows; i++)
            {
                int token = tokens[i] * width, position = (Length + i / texts) * width;
                for (int c = 0; c < width; c++)
                {
                    input[i * width + c] = (float)decoder.embeddings[token + c] + decoder.positions[position + c];
                }
            }
            DeviceBuffer x = g.Upload(input), h = g.F.Rent((long)rows * width), y = g.F.Rent((long)rows * width);
            long before = (long)Length * texts * width * sizeof(float), bytes = (long)rows * width * sizeof(float);
            int all = (Length + added) * texts;
            for (int i = 0; i < decoder.layers; i++)
            {
                string at = $"layers.{i}.", a = at + "self_attn.", c = at + "encoder_attn.";
                Norm(x, h, rows, at + "self_attn_layer_norm");
                DeviceBuffer q = g.F.Linear(h, rows, width, w[a + "q_proj.weight"], w[a + "q_proj.bias"], width);
                g.F.Linear(h, rows, width, w[a + "k_proj.weight"], DeviceBuffer.None, width, into: keys[i].Slice(before, bytes));
                g.F.Linear(h, rows, width, w[a + "v_proj.weight"], w[a + "v_proj.bias"], width, into: values[i].Slice(before, bytes));
                g.Kernels.AttendFloat(g.Stream, q, keys[i], values[i], y, rows, all, heads, heads, HeadWidth, texts);
                g.F.Linear(y, rows, width, w[a + "out_proj.weight"], w[a + "out_proj.bias"], width, residual: x, into: x);

                Norm(x, h, rows, at + "encoder_attn_layer_norm");
                g.F.Linear(h, rows, width, w[c + "q_proj.weight"], w[c + "q_proj.bias"], width, into: q);
                for (int s = 0; s < watched.Count; s++)
                {
                    if (watched[s].Layer == i)
                    {
                        g.Kernels.AttentionScores(g.Stream, q, heard.Keys[i], scores[s], rows, heardRows, heads, HeadWidth, watched[s].Head);
                    }
                }
                q = g.F.Narrow(q, (long)rows * width);
                g.Kernels.AttendHeard(g.Stream, q, heard.Keys[i], heard.Values[i], y, rows, WhisperEncoder.Rows, heads);
                g.F.Linear(y, rows, width, w[c + "out_proj.weight"], w[c + "out_proj.bias"], width, residual: x, into: x);
                g.Return(q);

                Norm(x, h, rows, at + "final_layer_norm");
                DeviceBuffer inner = g.F.Linear(h, rows, width, w[at + "fc1.weight"], w[at + "fc1.bias"], 4 * width);
                g.Unary(UnaryOp.Gelu, inner, (long)rows * 4 * width);
                g.F.Linear(inner, rows, 4 * width, w[at + "fc2.weight"], w[at + "fc2.bias"], width, residual: x, into: x);
                g.Return(inner);
            }
            g.Return(h, y);
            Length += added;
            return x;
        }

        private void Norm(DeviceBuffer x, DeviceBuffer y, int rows, string name) =>
            g.Kernels.LayerNorm(g.Stream, x, decoder.w[name + ".weight"], decoder.w[name + ".bias"], y, rows, width);

        public void Dispose()
        {
            g.Stream.Synchronize();
            g.Return(keys);
            g.Return(values);
        }
    }

    public void Dispose() => w.Dispose();
}
