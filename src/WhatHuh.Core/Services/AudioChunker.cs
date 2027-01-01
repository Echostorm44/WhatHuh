using WhatHuh.Core.Models;

namespace WhatHuh.Core.Services;

/// <summary>
/// Cuts a whole recording into pieces of up to 28 seconds, each ending at a quiet moment. Whisper works on 30 seconds
/// at a time and reads unclear words from the ones around them, so it gets long pieces, and all of the audio: anything
/// left out here can never become a subtitle. Each piece is transcribed afresh, so a repetition loop can't outlive it.
/// </summary>
public static class AudioChunker
{
    private const int FramesPerSecond = 10;
    private const int MaxFrames = 28 * FramesPerSecond;
    private const int MinFrames = 18 * FramesPerSecond;

    public static List<SpeechSegment> Split(Recording recording, CancellationToken cancellationToken = default)
    {
        var buffer = new float[Recording.SampleRate / FramesPerSecond];
        var loudness = new List<float>();
        for (int start = 0; start < recording.Length; start += buffer.Length)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var read = recording.Read(start, buffer);
            var sum = 0f;
            for (int i = 0; i < read; i++)
            {
                sum += Math.Abs(buffer[i]);
            }
            loudness.Add(sum / read);
        }

        return FindChunks(loudness, recording.Seconds)
            .Select(c => new SpeechSegment((int)(c.Start * Recording.SampleRate), (int)(c.End * Recording.SampleRate), c.Start, c.End))
            .ToList();
    }

    /// <summary>Chunks as seconds, from the loudness of each tenth of a second. They touch, and cover everything.</summary>
    public static List<(float Start, float End)> FindChunks(IReadOnlyList<float> loudness, float totalSeconds)
    {
        var chunks = new List<(float Start, float End)>();
        var start = 0;

        while (loudness.Count - start > MaxFrames)
        {
            // The middle of the quietest 0.3 seconds
            var cut = start + MinFrames;
            var quietest = float.MaxValue;
            for (int i = start + MinFrames; i < start + MaxFrames - 1; i++)
            {
                var level = loudness[i - 1] + loudness[i] + loudness[i + 1];
                if (level < quietest)
                {
                    quietest = level;
                    cut = i;
                }
            }

            chunks.Add(((float)start / FramesPerSecond, (float)cut / FramesPerSecond));
            start = cut;
        }

        if (start < loudness.Count)
        {
            chunks.Add(((float)start / FramesPerSecond, totalSeconds));
        }

        return chunks;
    }
}
