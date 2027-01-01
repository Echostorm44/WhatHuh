using System.Globalization;
using System.Text;

namespace WhatHuh.Speech;

/// <summary>
/// Times words from what Cohere Transcribe's encoder heard. One head hears word pieces, 12.5 times a second, and the likeliest
/// path of the transcript through those gives each word a place; another hears where words start and end, 100 times a
/// second, and settles the edges near it.
/// </summary>
internal sealed class CohereTimer : IDisposable
{
    public const int OrderLayer = 8, EdgeLayer = 24;
    private const int Hidden = 256, Taps = 5, Blocks = 4;
    private const double FrameSeconds = 0.01;

    // The maker's settings: how far an edge may move from its place, what each frame of that costs, and the shortest word.
    private const int Reach = 48, ShortestWord = 6;
    private const double MoveCost = 0.05;

    private readonly Gpu g;
    private readonly EncoderWeights w;
    private readonly CohereTokenizer pieces;
    private readonly float[] parts;
    private readonly float[][] norms;
    private readonly int blank, labels;

    public CohereTimer(Gpu g, ModelFile file, CohereTokenizer pieces)
    {
        this.g = g;
        this.pieces = pieces;
        blank = pieces[CohereTokenizer.Space.ToString()];
        labels = blank + 1;
        Dictionary<string, float[]> host = EncoderWeights.Read(file, "aux_ctc.");
        parts = host["boundary_head.sub"];
        norms = [.. Enumerable.Range(0, Blocks).SelectMany(b => new[] { host[$"boundary_head.blocks.{b}.norm.weight"], host[$"boundary_head.blocks.{b}.norm.bias"] })];
        SplitTaps(host, "boundary_head.mel_proj.weight", Hidden, CohereEncoder.MelBands);
        for (int b = 0; b < Blocks; b++)
        {
            SplitTaps(host, $"boundary_head.blocks.{b}.conv.weight", Hidden, Hidden);
        }
        string order = host.Keys.Single(k => k.StartsWith("heads.") && k.EndsWith(".weight"));
        host["order.weight"] = host[order];
        host["order.bias"] = host[order[..^"weight".Length] + "bias"];
        foreach (string name in host.Keys.Where(k => k.StartsWith("heads.")).ToArray())
        {
            host.Remove(name);
        }
        w = new EncoderWeights(g, host);
    }

    // A convolution over time, [outputs][inputs][taps], as a matrix for each tap.
    private static void SplitTaps(Dictionary<string, float[]> host, string name, int outputs, int inputs)
    {
        float[] all = host[name];
        host.Remove(name);
        for (int tap = 0; tap < Taps; tap++)
        {
            float[] one = new float[outputs * inputs];
            for (int i = 0; i < one.Length; i++)
            {
                one[i] = all[i * Taps + tap];
            }
            host[$"{name}.{tap}"] = one;
        }
    }

    /// <summary>When each word starts and ends, in seconds, or null for one with nothing to hear, such as a dash.</summary>
    public (double Start, double End)?[] Time(CohereEncoder.Heard heard, string[] words)
    {
        var times = new (double, double)?[words.Length];
        var letters = new List<int>();
        var owner = new List<int>();
        for (int i = 0; i < words.Length; i++)
        {
            string plain = Plain(words[i]);
            if (plain.Length == 0)
            {
                continue;
            }
            foreach (int label in pieces.Encode(plain).Where(l => l != blank))
            {
                letters.Add(label);
                owner.Add(i);
            }
        }
        if (letters.Count == 0)
        {
            return times;
        }

        DeviceBuffer logits = g.F.Linear(heard.Order, heard.Count, CohereEncoder.Width, w["order.weight"], w["order.bias"], labels);
        float[] log = g.Download(logits, (long)heard.Count * labels);
        g.Return(logits);
        Parallel.For(0, heard.Count, f => CohereDecoder.ToLogProbabilities(log.AsSpan(f * labels, labels)));

        // Fast speech can have more pieces than frames, so each frame may count as two.
        int[]? path = null;
        int split = 0;
        while (path is null && split < 2)
        {
            path = LikeliestPath(log, heard.Count, ++split, letters);
        }
        if (path is null)
        {
            return times;
        }
        var spans = new List<(int Word, double Start, double End)>();
        double step = (double)CohereEncoder.FramesPerRow / split;
        for (int f = 0; f < path.Length; f++)
        {
            if (path[f] % 2 == 0)
            {
                continue;
            }
            int word = owner[path[f] / 2];
            if (spans.Count > 0 && spans[^1].Word == word)
            {
                spans[^1] = spans[^1] with { End = (f + 1) * step };
            }
            else
            {
                spans.Add((word, f * step, (f + 1) * step));
            }
        }

        double[,] edges = Edges(heard);
        (int Start, int End)[]? placed = Place(edges, heard.MelFrames + 1, spans);
        for (int i = 0; i < spans.Count; i++)
        {
            times[spans[i].Word] = placed is null
                ? (spans[i].Start * FrameSeconds, Math.Min(spans[i].End, heard.MelFrames) * FrameSeconds)
                : (placed[i].Start * FrameSeconds, placed[i].End * FrameSeconds);
        }
        return times;
    }

    // A word as the head was taught it: lower case, and no punctuation but the point in a number.
    internal static string Plain(string word)
    {
        string lower = word.Normalize(NormalizationForm.FormKC).ToLowerInvariant().Replace("ß", "ss");
        var plain = new StringBuilder();
        for (int i = 0; i < lower.Length; i++)
        {
            char c = lower[i];
            bool Digit(int at) => at >= 0 && at < lower.Length && char.IsNumber(lower[at]);
            if (c == '.' ? Digit(i - 1) && Digit(i + 1) : !(char.IsPunctuation(c) || char.IsSymbol(c) || char.IsControl(c) || char.GetUnicodeCategory(c) == UnicodeCategory.Format))
            {
                plain.Append(c);
            }
        }
        return plain.ToString();
    }

    // The state at each frame: 2n + 1 is piece n, even states the blanks around them. Null if they can't fit.
    private int[]? LikeliestPath(float[] log, int rows, int split, List<int> letters)
    {
        int states = 2 * letters.Count + 1, frames = rows * split;
        int Symbol(int state) => state % 2 == 0 ? blank : letters[state / 2];
        double[] score = new double[states], next = new double[states];
        byte[,] back = new byte[frames, states];
        Array.Fill(score, double.NegativeInfinity);
        score[0] = log[Symbol(0)];
        score[1] = log[Symbol(1)];
        for (int f = 1; f < frames; f++)
        {
            int row = f / split * labels;
            for (int s = 0; s < states; s++)
            {
                double best = score[s];
                byte step = 0;
                if (s > 0 && score[s - 1] > best)
                {
                    (best, step) = (score[s - 1], 1);
                }
                if (s > 1 && s % 2 == 1 && Symbol(s) != Symbol(s - 2) && score[s - 2] > best)
                {
                    (best, step) = (score[s - 2], 2);
                }
                next[s] = best + log[row + Symbol(s)];
                back[f, s] = step;
            }
            (score, next) = (next, score);
        }
        int at = score[states - 1] > score[states - 2] ? states - 1 : states - 2;
        if (double.IsNegativeInfinity(score[at]))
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

    // How much each spectrogram frame sounds like a word's start and its end, as log probabilities, [frame][start, end],
    // and once more for the last, which is where the last word can end.
    private double[,] Edges(CohereEncoder.Heard heard)
    {
        int frames = heard.MelFrames;
        DeviceBuffer small = g.F.Linear(heard.Edges, heard.Count, CohereEncoder.Width, w["boundary_head.enc_proj.weight"], w["boundary_head.enc_proj.bias"], Hidden);
        float[] coarse = g.Download(small, (long)heard.Count * Hidden);
        g.Return(small);
        float[] fine = new float[frames * Hidden];
        for (int f = 0; f < Math.Min(frames, heard.Count * CohereEncoder.FramesPerRow); f++)
        {
            int row = f / CohereEncoder.FramesPerRow * Hidden, part = f % CohereEncoder.FramesPerRow * Hidden;
            for (int c = 0; c < Hidden; c++)
            {
                fine[f * Hidden + c] = coarse[row + c] + parts[part + c];
            }
        }
        DeviceBuffer x = g.Upload(fine);
        Convolve(heard.Mel, frames, CohereEncoder.MelBands, "boundary_head.mel_proj", 1, x, residual: x);
        for (int b = 0; b < Blocks; b++)
        {
            string at = $"boundary_head.blocks.{b}";
            float[] normed = g.Download(x, (long)frames * Hidden);
            Normalise(normed, norms[2 * b], norms[2 * b + 1]);
            DeviceBuffer y = g.F.Rent((long)frames * Hidden);
            Convolve(normed, frames, Hidden, at + ".conv", 1 << b, y, residual: default);
            g.Unary(UnaryOp.Silu, y, (long)frames * Hidden);
            g.F.Linear(y, frames, Hidden, w[at + ".pw.weight"], w[at + ".pw.bias"], Hidden, residual: x, into: x);
            g.Return(y);
        }
        DeviceBuffer said = g.F.Linear(x, frames, Hidden, w["boundary_head.out.weight"], w["boundary_head.out.bias"], 2);
        float[] logits = g.Download(said, frames * 2L);
        g.Return(x, said);
        double[,] edges = new double[frames + 1, 2];
        for (int f = 0; f <= frames; f++)
        {
            for (int side = 0; side < 2; side++)
            {
                edges[f, side] = -Math.Log(1 + Math.Exp(-(double)logits[Math.Min(f, frames - 1) * 2 + side]));
            }
        }
        return edges;
    }

    // y = x convolved over time + residual: a multiply for each tap, over x shifted, with silence past its ends.
    private void Convolve(float[] x, int frames, int inputs, string name, int spread, DeviceBuffer y, DeviceBuffer residual)
    {
        int margin = Taps / 2 * spread;
        float[] padded = new float[(frames + 2 * margin) * inputs];
        x.AsSpan(0, frames * inputs).CopyTo(padded.AsSpan(margin * inputs));
        DeviceBuffer wide = g.Upload(padded);
        for (int tap = 0; tap < Taps; tap++)
        {
            DeviceBuffer shifted = wide.Slice((long)tap * spread * inputs * sizeof(float), (long)frames * inputs * sizeof(float));
            g.F.Linear(shifted, frames, inputs, w[$"{name}.weight.{tap}"], tap == 0 ? w[name + ".bias"] : DeviceBuffer.None, Hidden,
                residual: tap == 0 ? residual : y, into: y);
        }
        g.Return(wide);
    }

    // Group norm with one group: over every value of the clip at once.
    private static void Normalise(float[] x, float[] scale, float[] shift)
    {
        double mean = 0, spread = 0;
        foreach (float v in x)
        {
            mean += v;
        }
        mean /= x.Length;
        foreach (float v in x)
        {
            spread += (v - mean) * (v - mean);
        }
        double inverse = 1 / Math.Sqrt(spread / x.Length + 1e-5);
        for (int i = 0; i < x.Length; i++)
        {
            int c = i % Hidden;
            x[i] = (float)((x[i] - mean) * inverse * scale[c] + shift[c]);
        }
    }

    // The best start and end for every word, in order and each near its place. Null if they don't fit.
    private static (int, int)[]? Place(double[,] edges, int positions, List<(int Word, double Start, double End)> spans)
    {
        const double unreachable = -1e18;
        int count = spans.Count * 2;
        var lows = new int[count];
        var froms = new int[count][];
        double[] previous = [];
        for (int edge = 0; edge < count; edge++)
        {
            double anchor = edge % 2 == 0 ? spans[edge / 2].Start : spans[edge / 2].End;
            int low = (int)Math.Max(0, Math.Floor(anchor - Reach)), high = (int)Math.Min(positions - 1, Math.Ceiling(anchor + Reach));
            if (low > high)
            {
                return null;
            }
            double[] values = new double[high - low + 1];
            int[] from = new int[values.Length];
            int gap = edge % 2 == 1 ? ShortestWord : 0, seen = 0, best = 0;
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = edges[low + i, edge % 2] - MoveCost * Math.Abs(low + i - anchor);
                if (edge == 0)
                {
                    continue;
                }
                int latest = Math.Min(low + i - gap, lows[edge - 1] + previous.Length - 1) - lows[edge - 1];
                for (; seen <= latest; seen++)
                {
                    if (previous[seen] >= previous[best])
                    {
                        best = seen;
                    }
                }
                from[i] = best;
                values[i] = latest >= 0 && previous[best] > unreachable / 2 ? values[i] + previous[best] : unreachable;
            }
            if (values.Max() < unreachable / 2)
            {
                return null;
            }
            (lows[edge], froms[edge], previous) = (low, from, values);
        }
        var placed = new (int Start, int End)[spans.Count];
        int at = Array.IndexOf(previous, previous.Max());
        for (int edge = count - 1; edge >= 0; edge--)
        {
            placed[edge / 2] = edge % 2 == 1 ? (0, lows[edge] + at) : (lows[edge] + at, placed[edge / 2].End);
            at = froms[edge][at];
        }
        return placed;
    }

    public void Dispose() => w.Dispose();
}
