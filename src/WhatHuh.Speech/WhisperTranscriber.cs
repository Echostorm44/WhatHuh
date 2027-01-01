namespace WhatHuh.Speech;

/// <param name="Start">When it starts, or null if it's nothing that can be heard.</param>
public readonly record struct WhisperWord(string Text, double? Start);

/// <summary>A line of what's said.</summary>
/// <param name="Start">Whisper's own guess at when it starts, which can be seconds out. So can <paramref name="End"/>.</param>
/// <param name="FirstHeard">When its first sound is heard, or null if there's none.</param>
/// <param name="LastHeard">When its last token starts to be heard.</param>
public sealed record WhisperLine(string Text, double Start, double End, double? FirstHeard, double? LastHeard, List<WhisperWord> Words);

/// <summary>Whisper, in any of its sizes, run on an NVIDIA GPU.</summary>
public sealed class WhisperTranscriber : IDisposable
{
    public const int SampleRate = 16000;

    private const int FramesPerSecond = 100;

    // Too little to hold a line.
    private const int LeastFrames = FramesPerSecond, LeastSamples = SampleRate / 10;

    // In the order of their tokens. The last is only in large-v3.
    private static readonly (string Code, string Name)[] languages = [.. ("en English zh Chinese de German es Spanish ru Russian ko Korean fr French ja Japanese " +
        "pt Portuguese tr Turkish pl Polish ca Catalan nl Dutch ar Arabic sv Swedish it Italian id Indonesian hi Hindi fi Finnish vi Vietnamese he Hebrew uk Ukrainian " +
        "el Greek ms Malay cs Czech ro Romanian da Danish hu Hungarian ta Tamil no Norwegian th Thai ur Urdu hr Croatian bg Bulgarian lt Lithuanian la Latin mi Maori " +
        "ml Malayalam cy Welsh sk Slovak te Telugu fa Persian lv Latvian bn Bengali sr Serbian az Azerbaijani sl Slovenian kn Kannada et Estonian mk Macedonian br Breton " +
        "eu Basque is Icelandic hy Armenian ne Nepali mn Mongolian bs Bosnian kk Kazakh sq Albanian sw Swahili gl Galician mr Marathi pa Punjabi si Sinhala km Khmer " +
        "sn Shona yo Yoruba so Somali af Afrikaans oc Occitan ka Georgian be Belarusian tg Tajik sd Sindhi gu Gujarati am Amharic yi Yiddish lo Lao uz Uzbek fo Faroese " +
        "ht Haitian ps Pashto tk Turkmen nn Nynorsk mt Maltese sa Sanskrit lb Luxembourgish my Myanmar bo Tibetan tl Tagalog mg Malagasy as Assamese tt Tatar haw Hawaiian " +
        "ln Lingala ha Hausa ba Bashkir jw Javanese su Sundanese yue Cantonese").Split(' ').Chunk(2).Select(p => (p[0], p[1]))];

    /// <summary>The code for a language given as its code or its English name, or null if Whisper doesn't know it.</summary>
    public static string? FindLanguage(string language) =>
        languages.FirstOrDefault(l => l.Code.Equals(language, StringComparison.OrdinalIgnoreCase) || l.Name.Equals(language, StringComparison.OrdinalIgnoreCase)).Code;

    /// <summary>Why it can't run on this PC, or null if it can.</summary>
    public static string? FindProblem() => CohereTranscriber.FindProblem();

    private readonly Gpu g;
    private readonly WhisperEncoder ears;
    private readonly WhisperDecoder decoder;
    private readonly WhisperTokenizer tokenizer;
    private readonly WhisperWriter writer;
    private readonly WhisperModel model;

    public string DeviceName => g.Context.Device.Name;

    public WhisperTranscriber(string modelPath, WhisperModel model)
    {
        this.model = model;
        using var file = new ModelFile(modelPath);
        g = new Gpu(DType.F16);
        try
        {
            ears = new WhisperEncoder(g, file);
            decoder = new WhisperDecoder(g, file);
        }
        catch
        {
            ears?.Dispose();
            g.Dispose();
            throw;
        }
        tokenizer = new WhisperTokenizer(decoder.Vocabulary);
        writer = new WhisperWriter(decoder, tokenizer);
    }

    /// <summary>What's said in some mono 16 kHz samples, best no longer than the 30 seconds Whisper hears at once.</summary>
    /// <param name="language">A code from <see cref="FindLanguage"/>, or null to let the model tell.</param>
    /// <param name="beams">How many texts are weighed against each other as they're written.</param>
    public List<WhisperLine> Transcribe(float[] samples, string? language, int beams = 1, CancellationToken cancel = default)
    {
        var lines = new List<WhisperLine>();
        if (samples.Length < LeastSamples)
        {
            return lines;
        }
        float[] mel = Mel.Whisper(samples, ears.Bands, WhisperEncoder.Frames, out int frames);
        int[]? prompt = null;
        var before = new List<int>();
        // Usually all in one go. What follows the last whole line in a window is heard again at the start of the next.
        for (int at = 0; at == 0 || frames - at > LeastFrames;)
        {
            cancel.ThrowIfCancellationRequested();
            int heardFrames = Math.Min(frames - at, WhisperEncoder.Frames);
            float[] window = mel[(at * ears.Bands)..((at + WhisperEncoder.Frames) * ears.Bands)];
            using var heard = new WhisperDecoder.Heard(decoder, ears.Hear(window));
            prompt ??= Prompt(language, heard);
            int[] asked = before.Count > 0 ? [tokenizer.Previous, .. before.TakeLast(WhisperDecoder.MaxTokens / 2 - 1), .. prompt] : prompt;
            (WhisperWriter.Text text, double temperature) = writer.Write(heard, asked, beams, cancel);
            (var spans, int used) = Divide(text.Tokens, heardFrames);
            lines.AddRange(Time(heard, prompt, spans, heardFrames, (double)at / FramesPerSecond));
            // A text that was hard to come by isn't one to go by.
            before = temperature < 0.5 ? [.. before, .. text.Tokens] : [];
            at += used;
        }
        return lines;
    }

    private int[] Prompt(string? language, WhisperDecoder.Heard heard)
    {
        if (!tokenizer.IsMultilingual)
        {
            return [tokenizer.Start];
        }
        int? known = language is null ? null : tokenizer.Language(Array.FindIndex(languages, l => l.Code == language));
        return [tokenizer.Start, known ?? writer.HearLanguage(heard), tokenizer.Transcribe];
    }

    // The lines between the times, and how many frames they took up.
    private (List<(List<int> Tokens, double Start, double End)> Lines, int Frames) Divide(List<int> tokens, int frames)
    {
        var lines = new List<(List<int> Tokens, double Start, double End)>();
        var line = new List<int>();
        double start = 0;
        foreach (int token in tokens)
        {
            if (!tokenizer.IsTime(token))
            {
                line.Add(token);
                continue;
            }
            double time = tokenizer.Seconds(token);
            if (line.Count > 0)
            {
                lines.Add((line, start, time));
                line = [];
            }
            start = time;
        }

        // A text that stops partway through a line, or at the start of one, goes on from the end of the last whole one.
        bool isWhole = tokens.Count > 1 && tokenizer.IsTime(tokens[^1]) && !tokenizer.IsTime(tokens[^2]);
        if (!isWhole && lines.Count > 0)
        {
            return (lines, Math.Min(frames, (int)Math.Round(lines[^1].End * FramesPerSecond)));
        }
        if (line.Count > 0)
        {
            lines.Add((line, start, (double)frames / FramesPerSecond));
        }
        return (lines, frames);
    }

    private List<WhisperLine> Time(WhisperDecoder.Heard heard, int[] prompt, List<(List<int> Tokens, double Start, double End)> lines, int frames, double offset)
    {
        int[] text = [.. lines.SelectMany(l => l.Tokens)];
        var result = new List<WhisperLine>();
        if (text.Length == 0)
        {
            return result;
        }
        int rows = Math.Max(1, frames / 2);
        using var session = new WhisperDecoder.Session(decoder, heard, 1);
        double[] starts = WhisperTimer.Time(session.Follow([.. prompt, tokenizer.NoTimes, .. text, tokenizer.End], model.TimingHeads, rows), rows, prompt.Length);
        int token = 0;
        foreach ((List<int> tokens, double start, double end) in lines)
        {
            double? first = null, last = null;
            var words = new List<(List<int> Tokens, double? Start)>();
            foreach (int t in tokens)
            {
                double when = starts[token++] + offset;
                if (words.Count == 0 || tokenizer.StartsWord(t))
                {
                    words.Add(([], null));
                }
                words[^1].Tokens.Add(t);
                if (IsSpoken(tokenizer.Decode([t])))
                {
                    first ??= when;
                    last = when;
                    words[^1] = words[^1] with { Start = words[^1].Start ?? when };
                }
            }
            result.Add(new(tokenizer.Decode(tokens), start + offset, end + offset, first, last,
                [.. words.Select(w => new WhisperWord(tokenizer.Decode(w.Tokens).Trim(), w.Start)).Where(w => w.Text.Length > 0)]));
        }
        return result;
    }

    // Not punctuation. Part of a character, as in Japanese, is.
    private static bool IsSpoken(string text) => text.Any(c => char.IsLetterOrDigit(c) || c == '\uFFFD');

    public void Dispose()
    {
        decoder.Dispose();
        ears.Dispose();
        g.Dispose();
    }
}
