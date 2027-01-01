using WhatHuh.Core.Models;
using WhatHuh.Speech;

namespace WhatHuh.Core.Services;

/// <summary>
/// Cohere Transcribe 2. It passes over quiet lines next to loud ones, so wherever it heard nothing for a while it listens to
/// just that part again.
/// </summary>
public sealed class CohereTranscriptionService(string modelPath, string language) : ClipTranscriptionService
{
    private const double MinGap = 1.5;
    private const double GapMargin = 0.3;

    // The last word of a sentence doesn't come this long after the rest
    private const double MaxWait = 5;

    // What it hears on the second listen has to be more than a stray word, and the model fairly sure of it
    private const int MinFoundWords = 2;
    private const double MinSureness = 0.8;

    private readonly CohereTranscriber Transcriber = new(modelPath);
    private readonly string? Language = CohereTranscriber.FindLanguage(language);

    public override string Runtime => $"CUDA on the {Transcriber.DeviceName}";

    protected override float OverlapSeconds => 2.5f;

    /// <summary>Why Cohere Transcribe can't be used here, or null if it can.</summary>
    public static string? FindProblem(string language) =>
        !IsAuto(language) && CohereTranscriber.FindLanguage(language) == null
            ? $"Cohere Transcribe doesn't know that language ({language}). It knows {string.Join(", ", CohereTranscriber.Languages.Values)}. " +
                "Choose a Whisper model for others."
            : CohereTranscriber.FindProblem();

    private static bool IsAuto(string language) => language.Equals("auto", StringComparison.OrdinalIgnoreCase);

    protected override Transcript Transcribe(float[] samples, CancellationToken cancellationToken)
    {
        var heard = Transcriber.Transcribe(samples, Language, cancellationToken);
        FixStrandedWords(heard.Words);
        var words = heard.Words.Concat(ListenAgain(samples, heard, cancellationToken))
            .OrderBy(w => w.Start)
            .Select(w => new SpokenWord(w.Text, TimeSpan.FromSeconds(w.Start), TimeSpan.FromSeconds(w.End)));
        return new([.. words], heard.IsSpaced);
    }

    /// <summary>Now and then it loses the end of a sentence, such as the "dokey." of "Okey dokey.", and times it seconds too late.</summary>
    private static void FixStrandedWords(List<HeardWord> words)
    {
        for (int i = 1; i < words.Count; i++)
        {
            var (before, word) = (words[i - 1], words[i]);
            if (word.Start - before.End > MaxWait && SubtitleSplitter.EndsSentence(word.Text) && 
                !SubtitleSplitter.EndsSentence(before.Text))
            {
                words[i] = word with { Start = before.End, End = before.End + Math.Min(word.End - word.Start, 0.5) };
            }
        }
    }

    /// <summary>The words found in the gaps between the ones already heard.</summary>
    private List<HeardWord> ListenAgain(float[] samples, HeardText heard, CancellationToken cancellationToken)
    {
        var found = new List<HeardWord>();
        if (heard.Words.Count == 0)
        {
            return found;
        }

        var length = (double)samples.Length / CohereTranscriber.SampleRate;
        var gapStart = 0.0;
        foreach (var gapEnd in heard.Words.Select(w => w.Start).Append(length).ToList())
        {
            if (gapEnd - gapStart >= MinGap)
            {
                found.AddRange(ListenTo(samples, gapStart, gapEnd, heard.IsSpaced, cancellationToken));
            }
            gapStart = heard.Words.Where(w => w.Start <= gapEnd).Select(w => w.End).Append(gapStart).Max();
        }
        return found;
    }

    private List<HeardWord> ListenTo(float[] samples, double start, double end, bool isSpaced, CancellationToken cancellationToken)
    {
        var from = (int)(Math.Max(0, start - GapMargin) * CohereTranscriber.SampleRate);
        var to = Math.Min(samples.Length, (int)((end + GapMargin) * CohereTranscriber.SampleRate));
        var again = Transcriber.Transcribe(samples[from..to], Language, cancellationToken);
        if (again.Sureness < MinSureness || again.IsSpaced != isSpaced || 
            (isSpaced && again.Words.Any(w => w.Text.Any(CohereTranscriber.IsUnspaced))))
        {
            return [];
        }

        // The margins may hold the ends of words that were already heard
        var offset = (double)from / CohereTranscriber.SampleRate;
        var words = again.Words
            .Select(w => w with { Start = w.Start + offset, End = w.End + offset })
            .Where(w => (w.Start + w.End) / 2 >= start && (w.Start + w.End) / 2 <= end)
            .ToList();
        return words.Count >= MinFoundWords ? words : [];
    }

    public override void Dispose() => Transcriber.Dispose();
}
