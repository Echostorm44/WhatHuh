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
        foreach (var chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (chunk.StartSeconds is float start && chunk.EndSeconds is float end)
            {
                var samples = await ReadSamplesAsync(audioFilePath, start, end);
                var heard = await Task.Run(() => Transcribe(samples, cancellationToken), cancellationToken);
                var offset = TimeSpan.FromSeconds(start);
                var words = heard.Words
                    .Select(w => w with { Start = w.Start + offset, End = w.End + offset })
                    .ToList();
                foreach (var subtitle in MakeSubtitles(words, heard.IsSpaced, TimeSpan.FromSeconds(end)))
                {
                    yield return subtitle;
                }
            }

            progress?.Report((double)++done / chunks.Count);
        }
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

    private static IEnumerable<TranscriptionResult> MakeSubtitles(List<SpokenWord> words, bool isSpaced, TimeSpan chunkEnd)
    {
        // Before they're cut up: a phrase stuck on repeat can run over several sentences
        words = SubtitleCleaner.CollapseLoops(words);

        var first = 0;
        var length = 0;
        for (int i = 0; i < words.Count; i++)
        {
            length += words[i].Text.Length;
            var isLast = i + 1 == words.Count;
            var next = isLast ? chunkEnd : words[i + 1].Start;
            if (!isLast && next - words[i].OffScreen < Pause &&
                !(SubtitleSplitter.EndsSentence(words[i].Text) && next - words[first].Start >= MinSentence) &&
                !(!isSpaced && length + words[i + 1].Text.Length > MaxUnspacedLength))
            {
                continue;
            }

            var spoken = words.GetRange(first, i + 1 - first);
            yield return new TranscriptionResult
            {
                Start = spoken[0].Start,
                End = words[i].OffScreen < next ? words[i].OffScreen : next,
                Text = string.Join(isSpaced ? " " : "", spoken.Select(w => w.Text)),
                Words = isSpaced ? spoken : []
            };
            first = i + 1;
            length = 0;
        }
    }
}
