using System.Text.RegularExpressions;
using WhatHuh.Core.Models;

namespace WhatHuh.Core.Services;

/// <summary>
/// Takes out what the speech model makes up over silence and music, and keeps subtitles on screen long enough to read. Voice
/// detection misses quiet and shouted lines, so where it hears nothing, only stock phrases are removed.
/// </summary>
public static partial class SubtitleCleaner
{
    private const int MaxRepeats = 3;
    private const int MaxLoopWords = 8;
    private const int MinLoopWords = 12;
    private static readonly TimeSpan MinDuration = TimeSpan.FromSeconds(1);

    // What the models write when there is nothing to hear, mostly learned from the ends of online videos.
    private static readonly HashSet<string> StockPhrases = new(StringComparer.Ordinal)
    {
        "thank you", "thanks", "thank you very much", "thank you so much", "thank you for watching",
        "thank you for watching this video", "thanks for watching", "thank you for listening",
        "please subscribe", "subscribe", "bye", "bye bye", "you", "the end", "to be continued", "transcript"
    };

    [GeneratedRegex(@"[^\p{L}\p{M}\p{N}\s]")]
    private static partial Regex Punctuation();

    [GeneratedRegex(@"\s+")]
    private static partial Regex Spaces();

    /// <param name="speech">Where voice detection heard speech, in order, or null when it's turned off.</param>
    public static List<TranscriptionResult> Clean(
        IEnumerable<TranscriptionResult> subtitles, IReadOnlyList<SpeechSegment>? speech)
    {
        var kept = new List<TranscriptionResult>();
        var previous = string.Empty;
        var repeats = 0;

        foreach (var subtitle in subtitles)
        {
            var (text, words) = CollapseLoops(subtitle.Text, subtitle.Words);
            var plain = Plain(text);
            if (plain.Length == 0)
            {
                continue;
            }

            repeats = plain == previous ? repeats + 1 : 1;
            previous = plain;
            var isSameLineAgain = repeats > 1 && kept.Count > 0 && subtitle.Start <= kept[^1].Start;
            if (repeats > MaxRepeats || isSameLineAgain)
            {
                continue;
            }

            if (speech != null && StockPhrases.Contains(plain) && 
                !HasSpeech(speech, subtitle.Start, subtitle.End))
            {
                continue;
            }

            kept.AddRange(SubtitleSplitter.Split(new TranscriptionResult
            {
                Start = subtitle.Start,
                End = subtitle.End,
                Text = text,
                Words = words
            }));
        }

        for (int i = 0; i < kept.Count; i++)
        {
            var subtitle = kept[i];
            subtitle.Sequence = i + 1;
            if (subtitle.End - subtitle.Start < MinDuration)
            {
                subtitle.End = subtitle.Start + MinDuration;
            }
            if (i + 1 < kept.Count && kept[i + 1].Start <= subtitle.Start)
            {
                // Two lines heard at the same moment take turns
                var end = kept[i + 1].End > subtitle.End ? kept[i + 1].End : subtitle.End;
                kept[i + 1].Start = subtitle.Start + (end - subtitle.Start) / 2;
                kept[i + 1].End = end;
            }
            if (i + 1 < kept.Count && subtitle.End > kept[i + 1].Start)
            {
                subtitle.End = kept[i + 1].Start;
            }
        }

        return kept;
    }

    public static List<SpokenWord> CollapseLoops(IReadOnlyList<SpokenWord> words) =>
        [.. CollapseLoops(string.Join(' ', words.Select(w => w.Text)), words).Words];

    /// <summary>A phrase stuck on repeat, said once. Short runs such as "Ho, ho, ho, ho!" are left alone.</summary>
    private static (string Text, IReadOnlyList<SpokenWord> Words) CollapseLoops(
        string text, IReadOnlyList<SpokenWord> spoken)
    {
        var words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var plain = words.Select(Plain).ToArray();
        var kept = new List<string>(words.Length);
        var times = new List<SpokenWord>(spoken.Count);
        var hasTimes = spoken.Count == words.Length;

        for (int i = 0; i < words.Length;)
        {
            var (length, count) = FindLoop(plain, i);
            kept.AddRange(words.AsSpan(i, length));
            if (hasTimes)
            {
                times.AddRange(spoken.Skip(i).Take(length));
            }
            i += length * count;
        }

        return (string.Join(' ', kept), times);
    }

    private static (int Length, int Count) FindLoop(string[] words, int start)
    {
        for (int length = 1; length <= MaxLoopWords && start + length * (MaxRepeats + 1) <= words.Length; length++)
        {
            var phrase = words.AsSpan(start, length);
            var count = 1;
            while (start + (count + 1) * length <= words.Length &&
                phrase.SequenceEqual(words.AsSpan(start + count * length, length)))
            {
                count++;
            }

            if (count > MaxRepeats && length * count >= MinLoopWords)
            {
                return (length, count);
            }
        }

        return (1, 1);
    }

    private static string Plain(string text) =>
        Spaces().Replace(Punctuation().Replace(text, string.Empty), " ").Trim().ToLowerInvariant();

    private static bool HasSpeech(IReadOnlyList<SpeechSegment> speech, TimeSpan start, TimeSpan end) =>
        speech.Any(s => s.StartSeconds < end.TotalSeconds && s.EndSeconds > start.TotalSeconds);
}
