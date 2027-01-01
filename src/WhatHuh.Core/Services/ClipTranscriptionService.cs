using System.Runtime.CompilerServices;
using NAudio.Wave;
using WhatHuh.Core.Models;

namespace WhatHuh.Core.Services;

/// <summary>
/// For models that write a whole chunk as one text and say when each word is spoken. The subtitles are made here from the words:
/// one for each sentence, or for what was said before a pause.
/// </summary>
public abstract class ClipTranscriptionService : ITranscriptionService
{
    // A sentence shorter than this shares its subtitle with the next one
    private static readonly TimeSpan MinSentence = TimeSpan.FromSeconds(1.2);
    private static readonly TimeSpan Pause = TimeSpan.FromSeconds(0.9);

    // Chinese and Japanese: about two lines
    private const int MaxUnspacedLength = 32;

    /// <param name="IsSpaced">Whether there are spaces between the words, which Chinese and Japanese don't have.</param>
    protected readonly record struct Transcript(List<SpokenWord> Words, bool IsSpaced = true);

    public abstract string Runtime { get; }

    /// <summary>
    /// How much is heard on either side of a chunk, so that its first and last words are heard as well as the rest. What's said
    /// there is left for the chunk it belongs to.
    /// </summary>
    protected virtual float OverlapSeconds => 0;

    /// <param name="samples">Mono, at 16 kHz.</param>
    /// <returns>Words timed from the start of the samples.</returns>
    protected abstract Transcript Transcribe(float[] samples, CancellationToken cancellationToken);

    public abstract void Dispose();

    public async IAsyncEnumerable<TranscriptionResult> TranscribeChunksAsync(
        string audioFilePath,
        List<SpeechSegment> chunks,
        IProgress<double>? progress = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var done = 0;
        var lastEnd = TimeSpan.Zero;
        // The sentence still being said where a chunk ends, which the next chunk carries on
        var unfinished = new List<SpokenWord>();
        var isSpaced = true;
        foreach (var chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (chunk.StartSeconds is float start && chunk.EndSeconds is float end)
            {
                var from = Math.Max(0, start - OverlapSeconds);
                var samples = await ReadSamplesAsync(audioFilePath, from, end + OverlapSeconds);
                var heard = await Task.Run(() => Transcribe(samples, cancellationToken), cancellationToken);
                var offset = TimeSpan.FromSeconds(from);
                var words = heard.Words
                    .Select(w => w with { Start = w.Start + offset, End = w.End + offset })
                    .Where(w => OverlapSeconds == 0 || IsWithin(w, start, end))
                    .ToList();

                // A word on the edge of two chunks can be timed a little differently in each
                for (int i = 0; i < words.Count; i++)
                {
                    var word = words[i];
                    var wordStart = word.Start > lastEnd ? word.Start : lastEnd;
                    words[i] = word with { Start = wordStart, End = word.End < wordStart ? wordStart : word.End };
                    lastEnd = words[i].End ?? wordStart;
                }

                if (words.Count > 0 && heard.IsSpaced != isSpaced)
                {
                    foreach (var subtitle in MakeSubtitles(unfinished, isSpaced, words[0].Start, true))
                    {
                        yield return subtitle;
                    }
                    isSpaced = heard.IsSpaced;
                }

                // Loops are collapsed before the words are cut up: a phrase stuck on repeat can run over several sentences
                unfinished.AddRange(SubtitleCleaner.CollapseLoops(words));
                foreach (var subtitle in MakeSubtitles(unfinished, isSpaced, TimeSpan.FromSeconds(end), done + 1 == chunks.Count))
                {
                    yield return subtitle;
                }
            }

            progress?.Report((double)++done / chunks.Count);
        }
    }

    private static bool IsWithin(SpokenWord word, float start, float end)
    {
        var middle = (word.Start + ((word.End ?? word.Start) - word.Start) / 2).TotalSeconds;
        return middle >= start && middle < end;
    }

    private static async Task<float[]> ReadSamplesAsync(string audioFilePath, float startSeconds, float endSeconds)
    {
        using var wav = await AudioChunker.ExtractAsync(audioFilePath, startSeconds, endSeconds);
        using var reader = new WaveFileReader(wav);
        var samples = new float[reader.SampleCount];
        var provider = reader.ToSampleProvider();
        var have = 0;
        int read;
        while (have < samples.Length && (read = provider.Read(samples, have, samples.Length - have)) > 0)
        {
            have += read;
        }
        return samples;
    }

    /// <summary>Takes the finished sentences off the front of <paramref name="words"/>, or everything if nothing follows.</summary>
    /// <param name="end">Nothing more is said before this.</param>
    private static List<TranscriptionResult> MakeSubtitles(List<SpokenWord> words, bool isSpaced, TimeSpan end, bool isAll)
    {
        var subtitles = new List<TranscriptionResult>();
        var first = 0;
        var length = 0;
        for (int i = 0; i < words.Count; i++)
        {
            length += words[i].Text.Length;
            var isLast = i + 1 == words.Count;
            var next = isLast ? end : words[i + 1].Start;
            var isPause = next - words[i].OffScreen >= Pause;
            var isSentence = SubtitleSplitter.EndsSentence(words[i].Text) && next - words[first].Start >= MinSentence;
            var isFull = !isSpaced && !isLast && length + words[i + 1].Text.Length > MaxUnspacedLength;
            if (!isPause && !isSentence && !isFull && !(isLast && isAll))
            {
                continue;
            }

            var spoken = words.GetRange(first, i + 1 - first);
            subtitles.Add(new TranscriptionResult
            {
                Start = spoken[0].Start,
                End = words[i].OffScreen < next || isLast ? words[i].OffScreen : next,
                Text = string.Join(isSpaced ? " " : "", spoken.Select(w => w.Text)),
                Words = isSpaced ? spoken : []
            });
            first = i + 1;
            length = 0;
        }
        words.RemoveRange(0, first);
        return subtitles;
    }
}
