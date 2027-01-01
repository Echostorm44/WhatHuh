using System.Buffers;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace WhatHuh.Core.Services;

/// <summary>
/// A recording as FFmpeg writes it for us: 16-bit mono samples at 16 kHz and nothing else, which is what the speech models take.
/// </summary>
public sealed class Recording : IDisposable
{
    public const int SampleRate = 16000;

    /// <summary>What to ask FFmpeg for.</summary>
    public const string FfmpegFormat = "-ar 16000 -ac 1 -c:a pcm_s16le -f s16le";

    private readonly SafeFileHandle File;

    /// <summary>How many samples there are.</summary>
    public int Length { get; }

    public float Seconds => (float)((double)Length / SampleRate);

    public Recording(string path)
    {
        File = System.IO.File.OpenHandle(path);
        Length = checked((int)(RandomAccess.GetLength(File) / sizeof(short)));
    }

    public void Dispose() => File.Dispose();

    /// <summary>Fills <paramref name="samples"/> from <paramref name="start"/> on.</summary>
    /// <returns>How many there were, which is fewer than asked for at the end of the recording.</returns>
    public int Read(int start, Span<float> samples)
    {
        var count = Math.Clamp(Length - start, 0, samples.Length);
        var rented = ArrayPool<short>.Shared.Rent(count);
        try
        {
            var bytes = MemoryMarshal.AsBytes(rented.AsSpan(0, count));
            var done = 0;
            while (done < bytes.Length)
            {
                var read = RandomAccess.Read(File, bytes[done..], (long)start * sizeof(short) + done);
                if (read == 0)
                {
                    throw new EndOfStreamException("The audio file got shorter while it was being read.");
                }
                done += read;
            }
            for (int i = 0; i < count; i++)
            {
                samples[i] = rented[i] / 32768f;
            }
        }
        finally
        {
            ArrayPool<short>.Shared.Return(rented);
        }
        return count;
    }

    /// <summary>Part of the recording.</summary>
    public float[] Read(float startSeconds, float endSeconds)
    {
        var start = Math.Clamp((int)(startSeconds * SampleRate), 0, Length);
        var end = Math.Clamp((int)(endSeconds * SampleRate), start, Length);
        var samples = new float[end - start];
        Read(start, samples);
        return samples;
    }
}
