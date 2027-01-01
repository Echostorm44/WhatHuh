namespace WhatHuh.Speech;

/// <summary>
/// Says when each word of a transcript is spoken. The first half of Granite Speech's encoder ends in a head that hears
/// characters, 50 times a second; the likeliest path of the transcript's letters through those gives every word its time.
/// </summary>
internal sealed class WordTimer : IDisposable
{
    private const int Characters = 348, Width = 1024, MelWidth = 160;
    private const double FrameSeconds = 0.02;

    private readonly Gpu g;
    private readonly EncoderWeights w;
    private readonly Conformer conformer;

    public WordTimer(Gpu g, ModelFile file)
    {
        this.g = g;
        Dictionary<string, float[]> host = EncoderWeights.Read(file, "timer.");
        for (int i = 0; i < CanaryModel.TimerLayers; i++)
        {
            string at = $"layers.{i}.";
            EncoderWeights.FoldBatchNorm(host, at + "conv.depth_conv.conv", at + "conv.batch_norm");
            EncoderWeights.Halve(host[at + "ff1.down_proj.bias"]);
            EncoderWeights.Halve(host[at + "ff2.down_proj.bias"]);
            float[] both = host[at + "attn.to_kv.weight"];
            host.Remove(at + "attn.to_kv.weight");
            host[at + "attn.to_k.weight"] = both[..(both.Length / 2)];
            host[at + "attn.to_v.weight"] = both[(both.Length / 2)..];
        }
        w = new EncoderWeights(g, host, name => name.EndsWith("rel_pos_emb.weight"));
        conformer = new Conformer(g, w, nemo: false);
    }

    /// <summary>When each word starts, in seconds, or null for one with nothing to hear, such as a dash.</summary>
    public double?[] Time(float[] samples, string[] words)
    {
        var starts = new double?[words.Length];
        var letters = new List<int>();
        var owner = new List<int>();
        for (int i = 0; i < words.Length; i++)
        {
            string plain = new([.. words[i].ToLowerInvariant().Where(char.IsLetterOrDigit)]);
            if (plain.Length == 0)
            {
                continue;
            }
            if (letters.Count > 0)
            {
                letters.Add(' ');
                owner.Add(-1);
            }
            foreach (char c in plain)
            {
                letters.Add(c < 256 ? c : 0);
                owner.Add(i);
            }
        }
        if (letters.Count == 0)
        {
            return starts;
        }

        float[] heard = Hear(samples, out int frames);
        int[]? path = LikeliestPath(heard, frames, letters);
        for (int f = frames - 1; path is not null && f >= 0; f--)
        {
            if (path[f] % 2 == 1 && owner[path[f] / 2] >= 0)
            {
                starts[owner[path[f] / 2]] = f * FrameSeconds;
            }
        }
        return starts;
    }

    // Log probabilities, [frames][Characters].
    private float[] Hear(float[] samples, out int frames)
    {
        DeviceBuffer input = g.Upload(Mel.Granite(samples, out frames));
        DeviceBuffer x = g.F.Linear(input, frames, MelWidth, w["input_linear.weight"], w["input_linear.bias"], Width);
        for (int i = 0; i < CanaryModel.TimerLayers; i++)
        {
            conformer.Layer(x, frames, $"layers.{i}.", DeviceBuffer.None);
        }
        DeviceBuffer said = g.F.Linear(x, frames, Width, w["out.weight"], w["out.bias"], Characters);
        g.Kernels.Softmax(g.Stream, said, frames, Characters);
        float[] log = g.Download(said, (long)frames * Characters);
        g.F.Return(input, x, said);
        for (int i = 0; i < log.Length; i++)
        {
            log[i] = MathF.Log(MathF.Max(log[i], 1e-12f));
        }
        return log;
    }

    // The state at each frame: 2n + 1 is letter n, even states the blanks (character 0) around them. Null if the letters can't fit.
    private static int[]? LikeliestPath(float[] log, int frames, List<int> letters)
    {
        int states = 2 * letters.Count + 1;
        int Symbol(int state) => state % 2 == 0 ? 0 : letters[state / 2];
        float[] score = new float[states], next = new float[states];
        byte[,] back = new byte[frames, states];
        Array.Fill(score, float.NegativeInfinity);
        score[0] = log[0];
        score[1] = log[Symbol(1)];
        for (int f = 1; f < frames; f++)
        {
            for (int s = 0; s < states; s++)
            {
                float best = score[s];
                byte step = 0;
                if (s > 0 && score[s - 1] > best)
                {
                    (best, step) = (score[s - 1], 1);
                }
                // From letter to letter without a blank, unless they're the same.
                if (s > 1 && s % 2 == 1 && Symbol(s) != Symbol(s - 2) && score[s - 2] > best)
                {
                    (best, step) = (score[s - 2], 2);
                }
                next[s] = best + log[f * Characters + Symbol(s)];
                back[f, s] = step;
            }
            (score, next) = (next, score);
        }

        int at = score[states - 1] > score[states - 2] ? states - 1 : states - 2;
        if (float.IsNegativeInfinity(score[at]))
        {
            return null;
        }
        int[] path = new int[frames];
        for (int f = frames - 1; f >= 0; f--)
        {
            path[f] = at;
            at -= back[f, at];
        }
        return path;
    }

    public void Dispose() => w.Dispose();
}
