namespace WhatHuh.Speech;

/// <summary>A word, and when it's said in seconds. Its punctuation comes with it.</summary>
public readonly record struct HeardWord(string Text, double Start, double End);

/// <param name="IsSpaced">Whether the words have spaces between them. In Chinese and Japanese they are a few characters each, with none.</param>
/// <param name="Sureness">How sure the model is of the text, from 0 to 1: the probability it gave each token, on (geometric) average.</param>
public sealed record HeardText(List<HeardWord> Words, bool IsSpaced, double Sureness);

/// <summary>Cohere Transcribe 2, run on an NVIDIA GPU.</summary>
public sealed class CohereTranscriber : IDisposable
{
    public const int SampleRate = 16000;

    /// <summary>The longest clip it was made for.</summary>
    public const int MaxSeconds = 35;

    private const int MostTokens = 448, Beams = 4;

    public static IReadOnlyDictionary<string, string> Languages { get; } = new Dictionary<string, string>
    {
        ["en"] = "English", ["fr"] = "French", ["de"] = "German", ["it"] = "Italian", ["es"] = "Spanish", ["pt"] = "Portuguese", ["el"] = "Greek",
        ["nl"] = "Dutch", ["pl"] = "Polish", ["ar"] = "Arabic", ["vi"] = "Vietnamese", ["zh"] = "Chinese", ["ja"] = "Japanese", ["ko"] = "Korean",
    };

    /// <summary>The code for a language given as its code or its English name, or null if it isn't one of <see cref="Languages"/>.</summary>
    public static string? FindLanguage(string language) =>
        Languages.FirstOrDefault(l => l.Key.Equals(language, StringComparison.OrdinalIgnoreCase) || l.Value.Equals(language, StringComparison.OrdinalIgnoreCase)).Key;

    /// <summary>Why it can't run on this PC, or null if it can.</summary>
    public static string? FindProblem() => OperatingSystem.IsWindows() ? GpuDetection.Detect().Problem : "WhatHuh's speech models only run on Windows.";

    private readonly Gpu g;
    private readonly CohereEncoder ears;
    private readonly CohereDecoder writer;
    private readonly CohereTimer timer;
    private readonly CohereTokenizer tokenizer;
    private readonly int end;

    public string DeviceName => g.Context.Device.Name;

    public CohereTranscriber(string modelPath)
    {
        using var file = new ModelFile(modelPath);
        tokenizer = new CohereTokenizer("cohere-pieces.json.gz");
        end = tokenizer["<|endoftext|>"];
        var made = new Stack<IDisposable>();
        T Keep<T>(T part) where T : IDisposable
        {
            made.Push(part);
            return part;
        }
        try
        {
            g = Keep(new Gpu(DType.BF16));
            ears = Keep(new CohereEncoder(g, file));
            writer = Keep(new CohereDecoder(g, file));
            timer = Keep(new CohereTimer(g, file, new CohereTokenizer("cohere-timing-pieces.json.gz")));
        }
        catch
        {
            while (made.TryPop(out IDisposable? part))
            {
                part.Dispose();
            }
            throw;
        }
    }

    // Verbatim, for what's said is what a subtitle should say. The other way leaves out "I mean" and "you know".
    private int[] Prompt(string? language) =>
        [tokenizer["▁"], tokenizer["<|startofcontext|>"], tokenizer["<|startoftranscript|>"], tokenizer["<|pnc|>"], tokenizer["<|verbatim|>"],
            tokenizer[language is null ? "<|unklang|>" : $"<|{language}|>"]];

    /// <summary>What's said in a clip of mono 16 kHz samples, up to <see cref="MaxSeconds"/> long.</summary>
    /// <param name="language">One of <see cref="Languages"/>, or null to let the model tell.</param>
    public HeardText Transcribe(float[] samples, string? language, CancellationToken cancel = default)
    {
        if (samples.Length > MaxSeconds * SampleRate)
        {
            throw new ArgumentException($"Cohere Transcribe takes at most {MaxSeconds} seconds at a time.", nameof(samples));
        }
        // Too short to hold a word, or for the spectrogram to be normalised.
        if (samples.Length < SampleRate / 10)
        {
            return new([], true, 1);
        }
        CohereEncoder.Heard heard = ears.Hear(samples);
        try
        {
            Text text = Write(heard, Prompt(language), cancel);
            List<int> tokens = text.Tokens;
            bool spaced = !IsUnspaced(tokenizer.Decode(tokens));
            string[] words = [.. Cut(tokens, spaced)];
            (double Start, double End)?[] times = timer.Time(heard, words);
            var result = new List<HeardWord>(words.Length);
            for (int i = 0; i < words.Length; i++)
            {
                // A word with nothing to hear goes where the one before it ended.
                double before = result.Count > 0 ? result[^1].End : 0;
                (double start, double stop) = times[i] ?? (before, before);
                result.Add(new HeardWord(words[i], start, stop));
            }
            return new(result, spaced, Math.Exp(text.PerToken));
        }
        finally
        {
            g.Stream.Synchronize();
            ears.Return(heard);
        }
    }

    // The text's words, or its tokens if there are no spaces. A character may take several tokens, which only make sense together.
    private IEnumerable<string> Cut(List<int> tokens, bool spaced)
    {
        for (int i = 0; i < tokens.Count;)
        {
            int next = i + 1;
            string text = tokenizer.Decode(tokens[i..next]);
            while (next < tokens.Count && (spaced ? !tokenizer.StartsWord(tokens[next]) : text.Contains('\uFFFD')))
            {
                next++;
                text = tokenizer.Decode(tokens[i..next]);
            }
            if (text.Length > 0)
            {
                yield return text;
            }
            i = next;
        }
    }

    private static bool IsUnspaced(string text) => text.Count(IsUnspaced) * 2 > text.Count(char.IsLetter);

    /// <summary>Whether it's a Chinese character or kana, which are written without spaces between words.</summary>
    public static bool IsUnspaced(char c) => c is >= '\u3040' and <= '\u30FF' or >= '\u3400' and <= '\u9FFF';

    private sealed record Text(List<int> Tokens, double Score)
    {
        public double PerToken => Score / (Tokens.Count + 1);
    }

    // Beam search: the likeliest few texts are kept at every token, and the one likeliest for its length wins.
    private Text Write(CohereEncoder.Heard heard, int[] prompt, CancellationToken cancel)
    {
        using var session = new CohereDecoder.Session(writer, heard, Beams, prompt.Length + MostTokens);
        float[] next = session.Read([.. prompt.SelectMany(token => Enumerable.Repeat(token, Beams))]);
        int vocabulary = next.Length / Beams;
        var texts = new List<Text> { new([], 0) };
        var done = new List<Text>();
        for (int length = 1; length < MostTokens; length++)
        {
            cancel.ThrowIfCancellationRequested();
            var best = new PriorityQueue<(int From, int Token, double Score), double>();
            for (int t = 0; t < texts.Count; t++)
            {
                for (int token = 0; token < vocabulary; token++)
                {
                    double score = texts[t].Score + next[t * vocabulary + token];
                    if (best.Count < 2 * Beams)
                    {
                        best.Enqueue((t, token, score), score);
                    }
                    else if (best.TryPeek(out _, out double least) && score > least)
                    {
                        best.DequeueEnqueue((t, token, score), score);
                    }
                }
            }
            var grown = new List<Text>();
            var from = new List<int>();
            foreach (var c in best.UnorderedItems.Select(i => i.Element).OrderByDescending(c => c.Score))
            {
                if (grown.Count == Beams)
                {
                    break;
                }
                Text text = texts[c.From];
                if (c.Token == end)
                {
                    done.Add(text with { Score = c.Score });
                }
                else
                {
                    grown.Add(new([.. text.Tokens, c.Token], c.Score));
                    from.Add(c.From);
                }
            }
            // A text still being written could at best end as it is now.
            if (grown.Count == 0 || done.Count >= Beams || (done.Count > 0 && grown.Max(t => t.PerToken) < done.Max(t => t.PerToken) - 0.5))
            {
                break;
            }
            texts = grown;
            while (from.Count < Beams)
            {
                from.Add(0);
            }
            session.Rearrange([.. from]);
            next = session.Read([.. Enumerable.Range(0, Beams).Select(i => texts[Math.Min(i, texts.Count - 1)].Tokens[^1])]);
        }
        return (done.Count > 0 ? done : texts).MaxBy(t => t.PerToken)!;
    }

    public void Dispose()
    {
        timer.Dispose();
        writer.Dispose();
        ears.Dispose();
        g.Dispose();
    }
}
