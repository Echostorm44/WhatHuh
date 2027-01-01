namespace WhatHuh.Core.Services;

/// <summary>The sound of a file as the speech models take it: mono, at 16 kHz. An hour takes 115 MB.</summary>
public sealed class Recording
{
    public const int SampleRate = 16000;

    private const int BlockLength = 1 << 20;

    private readonly List<short[]> Blocks = [];

    /// <summary>How many samples there are.</summary>
    public int Length { get; private set; }

    public float Seconds => (float)((double)Length / SampleRate);

    /// <summary>Puts more samples at the end.</summary>
    public void Add(ReadOnlySpan<short> samples)
    {
        while (samples.Length > 0)
        {
            var used = Length % BlockLength;
            if (used == 0)
            {
                Blocks.Add(new short[BlockLength]);
            }
            var count = Math.Min(samples.Length, BlockLength - used);
            samples[..count].CopyTo(Blocks[^1].AsSpan(used));
            samples = samples[count..];
            Length = checked(Length + count);
        }
    }

    /// <summary>Fills <paramref name="samples"/> from <paramref name="start"/> on.</summary>
    /// <returns>How many there were, which is fewer than asked for at the end of the recording.</returns>
    public int Read(int start, Span<float> samples)
    {
        var count = Math.Clamp(Length - start, 0, samples.Length);
        for (int i = 0; i < count; i++)
        {
            var at = start + i;
            samples[i] = Blocks[at / BlockLength][at % BlockLength] / 32768f;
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
