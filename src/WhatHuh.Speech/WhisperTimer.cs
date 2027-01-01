namespace WhatHuh.Speech;

/// <summary>
/// Tells when each token is said. Some of the writer's attention heads look at the sound of the word being written, so the best
/// path through what they look at, token by token and never backwards, is when each was said.
/// </summary>
internal static class WhisperTimer
{
    private const double SecondsPerRow = 0.02;
    private const int Smoothing = 7;

    /// <param name="scores">What each head looks at, [head][token][row], before the softmax.</param>
    /// <param name="first">The token before the text, whose row is where the text's first token is looked for.</param>
    /// <returns>When each token of the text is said.</returns>
    public static double[] Time(float[][] scores, int rows, int first)
    {
        int tokens = scores[0].Length / rows, count = tokens - 1 - first;
        foreach (float[] head in scores)
        {
            Parallel.For(0, tokens, t => Look(head.AsSpan(t * rows, rows)));
            // A spot every token looks at says nothing.
            Parallel.For(0, rows, r =>
            {
                double sum = 0, squares = 0;
                for (int t = 0; t < tokens; t++)
                {
                    double v = head[t * rows + r];
                    (sum, squares) = (sum + v, squares + v * v);
                }
                double mean = sum / tokens, deviation = Math.Sqrt(Math.Max(squares / tokens - mean * mean, 1e-30));
                for (int t = 0; t < tokens; t++)
                {
                    head[t * rows + r] = (float)((head[t * rows + r] - mean) / deviation);
                }
            });
        }

        // The cheapest way to each token and row, from the token before, the row before, or both.
        var cost = new double[count + 1, rows + 1];
        var steps = new (int Token, int Row)[count + 1, rows + 1];
        for (int t = 0; t <= count; t++)
        {
            for (int r = 0; r <= rows; r++)
            {
                if (t == 0 || r == 0)
                {
                    cost[t, r] = t == r ? 0 : double.PositiveInfinity;
                    continue;
                }
                double look = scores.Sum(head => (double)head[(first + t - 1) * rows + r - 1]) / scores.Length;
                double both = cost[t - 1, r - 1], token = cost[t - 1, r], row = cost[t, r - 1];
                (double best, steps[t, r]) = both < token && both < row ? (both, (1, 1)) : token < both && token < row ? (token, (1, 0)) : (row, (0, 1));
                cost[t, r] = best - look;
            }
        }

        var starts = new double[count];
        for (int t = count, r = rows; t > 0 && r > 0;)
        {
            starts[t - 1] = (r - 1) * SecondsPerRow;
            (int token, int row) = steps[t, r];
            (t, r) = (t - token, r - row);
        }
        // By the time the writer looks for the next token, this one is being said. Its own look takes in the silence before it.
        return starts[1..];
    }

    // Smoothed by medians, and then a softmax.
    private static void Look(Span<float> row)
    {
        float[] padded = new float[row.Length + Smoothing - 1];
        for (int i = 0; i < padded.Length; i++)
        {
            int at = Math.Abs(i - Smoothing / 2);
            padded[i] = row[Math.Clamp(at < row.Length ? at : 2 * (row.Length - 1) - at, 0, row.Length - 1)];
        }
        Span<float> near = stackalloc float[Smoothing];
        float most = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
        {
            padded.AsSpan(i, Smoothing).CopyTo(near);
            near.Sort();
            row[i] = near[Smoothing / 2];
            most = Math.Max(most, row[i]);
        }
        float total = 0;
        for (int i = 0; i < row.Length; i++)
        {
            row[i] = MathF.Exp(row[i] - most);
            total += row[i];
        }
        for (int i = 0; i < row.Length; i++)
        {
            row[i] /= total;
        }
    }
}
