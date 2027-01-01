using NAudio.Wave;
using NAudio.Wave.SampleProviders;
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

    public static List<SpeechSegment> Split(string wavPath, CancellationToken cancellationToken = default)
    {
        using var reader = new WaveFileReader(wavPath);
        var provider = reader.ToSampleProvider();
        var sampleRate = reader.WaveFormat.SampleRate;
        var buffer = new float[sampleRate / FramesPerSecond * reader.WaveFormat.Channels];
        var loudness = new List<float>();

        int read;
        while ((read = provider.Read(buffer, 0, buffer.Length)) > 0)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var sum = 0f;
            for (int i = 0; i < read; i++)
            {
                sum += Math.Abs(buffer[i]);
            }
            loudness.Add(sum / read);
        }

        return FindChunks(loudness, (float)reader.TotalTime.TotalSeconds)
            .Select(c => new SpeechSegment((int)(c.Start * sampleRate), (int)(c.End * sampleRate), c.Start, c.End))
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

    /// <summary>A piece of a recording as a 16 kHz WAV, which is what the speech models take.</summary>
    public static async Task<MemoryStream> ExtractAsync(
        string audioFilePath, float startSeconds, float endSeconds)
    {
        var memoryStream = new MemoryStream();

        await using var fileStream = File.OpenRead(audioFilePath);
        using var reader = new WaveFileReader(fileStream);

        var sampleRate = reader.WaveFormat.SampleRate;
        var blockAlign = reader.WaveFormat.BlockAlign;

        var startPosition = (long)(startSeconds * sampleRate) * blockAlign;
        var endPosition = (long)(endSeconds * sampleRate) * blockAlign;

        // Align to block boundaries
        startPosition = (startPosition / blockAlign) * blockAlign;
        endPosition = (endPosition / blockAlign) * blockAlign;

        reader.Position = startPosition;
        var bytesToRead = (int)(endPosition - startPosition);

        // Ensure we read complete blocks
        bytesToRead = (bytesToRead / blockAlign) * blockAlign;
        if (bytesToRead <= 0)
        {
            bytesToRead = blockAlign;
        }

        var buffer = new byte[bytesToRead];
        var bytesRead = reader.Read(buffer, 0, bytesToRead);

        var tempProvider = new RawSourceWaveStream(new MemoryStream(buffer, 0, bytesRead), reader.WaveFormat);
        var resampler = new WdlResamplingSampleProvider(tempProvider.ToSampleProvider(), 16000);

        WaveFileWriter.WriteWavFileToStream(memoryStream, resampler.ToWaveProvider16());
        memoryStream.Position = 0;

        return memoryStream;
    }

    /// <summary>Part of a recording as mono 16 kHz samples.</summary>
    public static async Task<float[]> ReadAsync(string audioFilePath, float startSeconds, float endSeconds)
    {
        using var wav = await ExtractAsync(audioFilePath, startSeconds, endSeconds);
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
}
