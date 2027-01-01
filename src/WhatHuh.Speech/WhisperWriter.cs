namespace WhatHuh.Speech;

/// <summary>Chooses the words: what the decoder thinks is likely, held to the rules Whisper's texts follow.</summary>
internal sealed class WhisperWriter(WhisperDecoder decoder, WhisperTokenizer tokenizer)
{
    /// <param name="PerToken">The log probability of each token, on average.</param>
    /// <param name="NoSpeech">The probability that nothing is said at all.</param>
    public sealed record Text(List<int> Tokens, double PerToken, double NoSpeech);

    // Half of what fits is left for the prompt.
    private const int MostTokens = WhisperDecoder.MaxTokens / 2 - 4;

    // Whisper never starts later than this many times in, when it knows its place.
    private const int LatestStart = 50;

    private const int Samples = 5, Recent = 32;
    private const double LeastPerToken = -1, MostNoSpeech = 0.6, LeastVariety = 2.4;

    private sealed record Draft(List<int> Tokens, double Score)
    {
        public double PerToken => Score / (Tokens.Count + 1);
    }

    /// <summary>The language that's spoken, as its token.</summary>
    public int HearLanguage(WhisperDecoder.Heard heard)
    {
        using var session = new WhisperDecoder.Session(decoder, heard, 1);
        float[] next = session.Read([tokenizer.Start]);
        return Enumerable.Range(tokenizer.Start + 1, tokenizer.Languages).MaxBy(t => next[t]);
    }

    /// <summary>
    /// What's said. If the likeliest text is stuck repeating itself, or too unlikely, it's drawn by chance instead, with the less likely
    /// words given more and more of one.
    /// </summary>
    public (Text Text, double Temperature) Write(WhisperDecoder.Heard heard, int[] prompt, int beams, CancellationToken cancel)
    {
        for (double temperature = 0; ; temperature += 0.2)
        {
            Text text = Write(heard, prompt, beams, temperature, cancel);
            bool silent = text.NoSpeech > MostNoSpeech && text.PerToken < LeastPerToken;
            if (silent)
            {
                return (text with { Tokens = [] }, temperature);
            }
            if ((text.PerToken >= LeastPerToken && !IsStuck(text.Tokens)) || temperature > 0.9)
            {
                return (text, temperature);
            }
        }
    }

    // Whether the last few tokens are the same few over and over, by their entropy.
    private static bool IsStuck(List<int> tokens) => tokens.Count > Recent &&
        -tokens.TakeLast(Recent).GroupBy(t => t).Sum(g => g.Count() / (double)Recent * Math.Log(g.Count() / (double)Recent)) < LeastVariety;

    private Text Write(WhisperDecoder.Heard heard, int[] prompt, int beams, double temperature, CancellationToken cancel)
    {
        int width = temperature > 0 ? Samples : beams, vocabulary = decoder.Vocabulary;
        using var session = new WhisperDecoder.Session(decoder, heard, width);
        int[] Each(IEnumerable<int> tokens) => [.. tokens.SelectMany(token => Enumerable.Repeat(token, width))];

        // Right after the start token is where it says if there's any speech.
        int start = Array.IndexOf(prompt, tokenizer.Start) + 1;
        float[] next = session.Read(Each(prompt[..start]));
        ToLogProbabilities(next.AsSpan(0, vocabulary));
        double noSpeech = Math.Exp(next[tokenizer.NoSpeech]);
        if (start < prompt.Length)
        {
            next = session.Read(Each(prompt[start..]));
        }

        var random = new Random(0);
        var drafts = Enumerable.Range(0, temperature > 0 ? width : 1).Select(_ => new Draft([], 0)).ToList();
        var done = new List<Draft>();
        for (int length = 0; length < MostTokens; length++)
        {
            cancel.ThrowIfCancellationRequested();
            Parallel.For(0, drafts.Count, i => Judge(next.AsSpan(i * vocabulary, vocabulary), drafts[i].Tokens));
            var choices = temperature > 0
                ? drafts.Select((d, i) => Draw(next.AsSpan(i * vocabulary, vocabulary), i, d.Score, temperature, random)).ToList()
                : FindLikeliest(next, vocabulary, drafts, width);
            var grown = new List<Draft>();
            var from = new List<int>();
            foreach ((int parent, int token, double score) in choices)
            {
                if (token == tokenizer.End)
                {
                    done.Add(drafts[parent] with { Score = score });
                }
                else if (grown.Count < width)
                {
                    grown.Add(new([.. drafts[parent].Tokens, token], score));
                    from.Add(parent);
                }
            }
            if (grown.Count == 0 || done.Count >= width)
            {
                break;
            }
            drafts = grown;
            while (from.Count < width)
            {
                from.Add(0);
            }
            if (length + 1 < MostTokens)
            {
                session.Rearrange([.. from]);
                next = session.Read([.. Enumerable.Range(0, width).Select(i => drafts[Math.Min(i, drafts.Count - 1)].Tokens[^1])]);
            }
        }
        Draft best = (done.Count > 0 ? done : drafts).MaxBy(d => d.PerToken)!;
        return new(best.Tokens, best.PerToken, noSpeech);
    }

    // Twice as many as are kept, for as many as that may be texts ending.
    private static List<(int From, int Token, double Score)> FindLikeliest(float[] next, int vocabulary, List<Draft> drafts, int width)
    {
        int wanted = width == 1 ? 1 : 2 * width;
        var best = new PriorityQueue<(int From, int Token, double Score), double>();
        for (int i = 0; i < drafts.Count; i++)
        {
            for (int token = 0; token < vocabulary; token++)
            {
                float likely = next[i * vocabulary + token];
                if (float.IsNegativeInfinity(likely))
                {
                    continue;
                }
                double score = drafts[i].Score + likely;
                if (best.Count < wanted)
                {
                    best.Enqueue((i, token, score), score);
                }
                else if (best.TryPeek(out _, out double least) && score > least)
                {
                    best.DequeueEnqueue((i, token, score), score);
                }
            }
        }
        return [.. best.UnorderedItems.Select(i => i.Element).OrderByDescending(c => c.Score)];
    }

    private static (int From, int Token, double Score) Draw(ReadOnlySpan<float> likely, int from, double score, double temperature, Random random)
    {
        double total = 0;
        foreach (float v in likely)
        {
            total += Math.Exp(v / temperature);
        }
        double left = random.NextDouble() * total;
        int last = 0;
        for (int token = 0; token < likely.Length; token++)
        {
            if (float.IsNegativeInfinity(likely[token]))
            {
                continue;
            }
            last = token;
            left -= Math.Exp(likely[token] / temperature);
            if (left <= 0)
            {
                break;
            }
        }
        return (from, last, score + likely[last]);
    }

    /// <summary>
    /// Turns logits into log probabilities, with what can't come next ruled out. A text is made of lines, each between two times:
    /// times come in pairs except at the very start and end, and never go back.
    /// </summary>
    private void Judge(Span<float> next, List<int> tokens)
    {
        const float never = float.NegativeInfinity;
        int times = tokenizer.FirstTime;
        next[(tokenizer.End + 1)..times].Fill(never);
        if (tokens.Count == 0)
        {
            next[..times].Fill(never);
            next[(times + LatestStart + 1)..].Fill(never);
        }
        else
        {
            bool afterTime = tokenizer.IsTime(tokens[^1]), afterPair = tokens.Count < 2 || tokenizer.IsTime(tokens[^2]);
            if (afterTime)
            {
                // A line starts with its text, and after one ends comes the next one's time or nothing.
                next[afterPair ? times.. : ..tokenizer.End].Fill(never);
            }
            int latest = tokens.FindLastIndex(tokenizer.IsTime);
            if (latest >= 0)
            {
                // No line takes no time, but the next can start as this one ends.
                next[times..(tokens[latest] + (afterTime && !afterPair ? 0 : 1))].Fill(never);
            }
        }
        ToLogProbabilities(next);

        // When a time is likelier than any one word, it's time for one.
        double anyTime = 0;
        foreach (float v in next[times..])
        {
            anyTime += Math.Exp(v);
        }
        float word = never;
        foreach (float v in next[..times])
        {
            word = Math.Max(word, v);
        }
        if (Math.Log(anyTime) > word && !float.IsNegativeInfinity(word))
        {
            next[..times].Fill(never);
            ToLogProbabilities(next);
        }
    }

    private static void ToLogProbabilities(Span<float> row) => CohereDecoder.ToLogProbabilities(row);
}
