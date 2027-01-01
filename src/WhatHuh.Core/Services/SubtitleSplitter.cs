using WhatHuh.Core.Models;
using WhatHuh.Core.Utilities;

namespace WhatHuh.Core.Services;

/// <summary>
/// Breaks a subtitle that takes more than two lines, or stays up through a long silence, into ones that follow the
/// speech. It prefers to break after a sentence, then at a pause or a comma, then near the middle.
/// </summary>
public static class SubtitleSplitter
{
    private static readonly TimeSpan LongPause = TimeSpan.FromSeconds(2.5);

    public static IEnumerable<TranscriptionResult> Split(TranscriptionResult subtitle)
    {
        var words = subtitle.Words.Count > 0 ? subtitle.Words : SpreadWords(subtitle);
        if (words.Count < 2)
        {
            return [subtitle];
        }

        var pieces = new List<TranscriptionResult>();
        Split(words, 0, words.Count, subtitle.End, pieces);
        return pieces;
    }

    private static void Split(IReadOnlyList<SpokenWord> words, int from, int to, TimeSpan end, 
        List<TranscriptionResult> pieces)
    {
        var text = string.Join(' ', words.Skip(from).Take(to - from).Select(w => w.Text));
        var pause = FindLongPause(words, from, to);

        if (to - from < 2 || (pause < 0 && SrtWriter.FitsOnScreen(text)))
        {
            pieces.Add(new TranscriptionResult
            {
                Start = words[from].Start,
                End = end,
                Text = text,
                Words = words.Skip(from).Take(to - from).ToList()
            });
            return;
        }

        var cut = pause >= 0 ? pause : FindBestCut(words, from, to, text.Length);
        var lastWordEnd = words[cut - 1].OffScreen;
        var nextStart = words[cut].Start;
        Split(words, from, cut, lastWordEnd < nextStart ? lastWordEnd : nextStart, pieces);
        Split(words, cut, to, end, pieces);
    }

    public static bool EndsSentence(string word) =>
        word.TrimEnd('"', '\'', '\u201D', '\u2019', ')') is [.., '.' or '?' or '!' or '\u2026' or '\u3002' or '\uFF1F' or '\uFF01'];

    private static int FindLongPause(IReadOnlyList<SpokenWord> words, int from, int to)
    {
        for (int i = from + 1; i < to; i++)
        {
            if (words[i].Start - words[i - 1].Start > LongPause)
            {
                return i;
            }
        }
        return -1;
    }

    private static int FindBestCut(IReadOnlyList<SpokenWord> words, int from, int to, int length)
    {
        var best = from + 1;
        var bestScore = double.MinValue;
        var before = 0;

        for (int i = from + 1; i < to; i++)
        {
            before += words[i - 1].Text.Length + 1;
            var word = words[i - 1].Text;
            var offCentre = Math.Abs(2.0 * before / length - 1);
            var pause = Math.Min((words[i].Start - words[i - 1].Start).TotalSeconds, 1.5);
            var score = pause * 0.3 - offCentre;

            if (EndsSentence(word))
            {
                score += 0.6;
            }
            else if (word.EndsWith(',') || word.EndsWith(';') || word.EndsWith(':'))
            {
                score += 0.3;
            }

            if (score > bestScore)
            {
                bestScore = score;
                best = i;
            }
        }
        return best;
    }

    /// <summary>Without word times, words are spread over the subtitle by their length.</summary>
    private static List<SpokenWord> SpreadWords(TranscriptionResult subtitle)
    {
        var texts = subtitle.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var total = texts.Sum(t => t.Length + 1);
        var words = new List<SpokenWord>(texts.Length);
        var before = 0;
        foreach (var text in texts)
        {
            words.Add(new SpokenWord(text, subtitle.Start + (subtitle.End - subtitle.Start) * ((double)before / total)));
            before += text.Length + 1;
        }
        return words;
    }
}
