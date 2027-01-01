namespace WhatHuh.Speech;

/// <summary>A word Canary heard and when it starts, in seconds from the start of the clip.</summary>
public readonly record struct TimedWord(string Text, double Start);

/// <summary>NVIDIA's Canary-Qwen 2.5B on WhatHuh's own CUDA kernels. English only. Needs an NVIDIA GPU, RTX 30 series or newer.</summary>
public sealed class CanaryTranscriber : IDisposable
{
    public const int SampleRate = 16000;

    // Clips are halved down to about this much when Canary gets stuck.
    private const int ShortestRetry = 3 * SampleRate;

    /// <summary>The longest clip Canary was trained on.</summary>
    public const int MaxSeconds = 40;

    private const int TokensPerSecond = 12, FewestTokens = 64;

    // "<|im_start|>user\nTranscribe the following: " and "<|im_end|>\n<|im_start|>assistant\n"
    private static readonly int[] Before = [151644, 872, 198, 3167, 3114, 279, 2701, 25, 220];
    private static readonly int[] After = [151645, 198, 151644, 77091, 198];

    private readonly Gpu g;
    private readonly CanaryEncoder ears;
    private readonly LanguageModel language;
    private readonly WordTimer timer;
    private readonly QwenTokenizer tokenizer = new();

    /// <summary>Why Canary can't run on this PC, or null if it can.</summary>
    public static string? FindProblem() => OperatingSystem.IsWindows() ? GpuDetection.Detect().Problem : "Canary only runs on Windows.";

    public string DeviceName => g.Context.Device.Name;

    public CanaryTranscriber(string modelPath)
    {
        using var file = new ModelFile(modelPath);
        var made = new Stack<IDisposable>();
        T Keep<T>(T part) where T : IDisposable
        {
            made.Push(part);
            return part;
        }
        try
        {
            g = Keep(new Gpu());
            ears = Keep(new CanaryEncoder(g, file));
            language = Keep(new LanguageModel(g, file));
            timer = Keep(new WordTimer(g, file));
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

    /// <summary>The words said in a clip of mono 16 kHz samples, up to <see cref="MaxSeconds"/> long.</summary>
    public List<TimedWord> Transcribe(float[] samples, CancellationToken cancel = default)
    {
        if (samples.Length > MaxSeconds * SampleRate)
        {
            throw new ArgumentException($"Canary takes at most {MaxSeconds} seconds at a time.", nameof(samples));
        }
        // Too short to hold a word, or for the spectrogram to be normalised.
        if (samples.Length < SampleRate / 10)
        {
            return [];
        }

        string text = Write(samples, cancel, out bool stuck);
        // Stuck on a phrase, it never gets to the rest of the clip. Cut differently, the same speech usually comes out.
        if (stuck && samples.Length >= 2 * ShortestRetry)
        {
            int middle = QuietestNearMiddle(samples);
            List<TimedWord> first = Transcribe(samples[..middle], cancel), second = Transcribe(samples[middle..], cancel);
            return [.. first, .. second.Select(w => w with { Start = w.Start + (double)middle / SampleRate })];
        }
        string[] words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0)
        {
            return [];
        }
        double?[] starts = timer.Time(samples, words);
        var result = new List<TimedWord>(words.Length);
        double previous = 0;
        for (int i = 0; i < words.Length; i++)
        {
            // A dash goes with the word after it.
            double start = starts[i] ?? starts.Skip(i).FirstOrDefault(s => s is not null) ?? previous;
            previous = Math.Max(previous, start);
            result.Add(new TimedWord(words[i], previous));
        }
        return result;
    }

    // The quietest tenth of a second in the middle third.
    private static int QuietestNearMiddle(float[] samples)
    {
        const int window = SampleRate / 10;
        int best = samples.Length / 2;
        float least = float.MaxValue;
        for (int at = samples.Length / 3; at + window <= samples.Length * 2 / 3; at += window)
        {
            float loudness = 0;
            foreach (float s in samples.AsSpan(at, window))
            {
                loudness += Math.Abs(s);
            }
            if (loudness < least)
            {
                (least, best) = (loudness, at + window / 2);
            }
        }
        return best;
    }

    private string Write(float[] samples, CancellationToken cancel, out bool stuck)
    {
        DeviceBuffer heard = ears.Hear(samples, out int tokens);
        int width = language.Width, length = Before.Length + tokens + After.Length;
        DeviceBuffer x = g.RentBf16((long)length * width);
        DeviceBuffer ids = g.Pool.Rent(Before.Length + After.Length, DType.I32);
        try
        {
            DeviceBuffer Rows(int from, int count) => x.Slice((long)from * width * sizeof(ushort), (long)count * width * sizeof(ushort));
            g.Stream.Upload<int>([.. Before, .. After], ids);
            language.Embed(ids.Slice(0, Before.Length * sizeof(int)), Before.Length, Rows(0, Before.Length));
            g.Kernels.Unary(g.Stream, UnaryOp.Copy, heard, DType.F32, Rows(Before.Length, tokens), DType.BF16, (long)tokens * width);
            language.Embed(ids.Slice(Before.Length * sizeof(int), After.Length * sizeof(int)), After.Length, Rows(Before.Length + tokens, After.Length));
            int most = Math.Max(FewestTokens, TokensPerSecond * samples.Length / SampleRate);
            (List<int> answer, stuck) = language.Generate(x, length, most, cancel);
            return tokenizer.Decode(answer);
        }
        finally
        {
            g.F.Return(heard, x, ids);
        }
    }

    public void Dispose()
    {
        timer.Dispose();
        language.Dispose();
        ears.Dispose();
        g.Dispose();
    }
}
