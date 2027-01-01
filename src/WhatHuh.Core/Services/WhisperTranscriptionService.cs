using System.Runtime.CompilerServices;
using WhatHuh.Core.Models;
using WhatHuh.Speech;

namespace WhatHuh.Core.Services;

/// <summary>Whisper, which writes a chunk as lines. Each becomes a subtitle, timed by its words.</summary>
public sealed class WhisperTranscriptionService(string modelPath, WhisperModel model, string language = "auto", int beamSize = 1) : ITranscriptionService
{
    // A word's time is when it begins, so the last one needs room to be said
    private static readonly TimeSpan LastWordLength = TimeSpan.FromSeconds(0.6);

    private readonly WhisperTranscriber Transcriber = new(modelPath, model);
    private readonly string? Language = WhisperTranscriber.FindLanguage(language);

    public string Runtime => $"CUDA on the {Transcriber.DeviceName}";

    /// <summary>Why Whisper can't be used here, or null if it can.</summary>
    public static string? FindProblem(string language) =>
        !language.Equals("auto", StringComparison.OrdinalIgnoreCase) && WhisperTranscriber.FindLanguage(language) == null
            ? $"Whisper doesn't know that language ({language}). Use a code such as en, or a name such as English."
            : WhisperTranscriber.FindProblem();

    public void Dispose() => Transcriber.Dispose();

    public async IAsyncEnumerable<TranscriptionResult> TranscribeChunksAsync(
        string audioFilePath,
        List<SpeechSegment> chunks,
        IProgress<double>? progress = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var sequence = 1;
        var done = 0;
        foreach (var chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (chunk.StartSeconds is float start && chunk.EndSeconds is float end)
            {
                var samples = await AudioChunker.ReadAsync(audioFilePath, start, end);
                var lines = await Task.Run(() => Transcriber.Transcribe(samples, Language, beamSize, cancellationToken), cancellationToken);
                foreach (var line in lines)
                {
                    yield return MakeResult(line, sequence++, TimeSpan.FromSeconds(start), TimeSpan.FromSeconds(end));
                }
            }

            progress?.Report((double)++done / chunks.Count);
        }
    }

    /// <summary>From the first word to the last. Whisper's own times can be seconds out in long audio.</summary>
    private static TranscriptionResult MakeResult(WhisperLine line, int sequence, TimeSpan chunkStart, TimeSpan chunkEnd)
    {
        var start = chunkStart + TimeSpan.FromSeconds(line.FirstHeard ?? line.Start);
        var end = line.LastHeard is double last
            ? chunkStart + TimeSpan.FromSeconds(last) + LastWordLength
            : chunkStart + TimeSpan.FromSeconds(line.End);
        if (end > chunkEnd)
        {
            end = chunkEnd;
        }

        var words = new List<SpokenWord>(line.Words.Count);
        var previous = start;
        foreach (var word in line.Words)
        {
            // A word with nothing to hear goes with the one before it
            var time = word.Start is double heard ? chunkStart + TimeSpan.FromSeconds(heard) : previous;
            previous = time < previous ? previous : time > end ? end : time;
            words.Add(new SpokenWord(word.Text, previous));
        }
        return new TranscriptionResult { Sequence = sequence, Start = start, End = end, Text = line.Text, Words = words };
    }
}
