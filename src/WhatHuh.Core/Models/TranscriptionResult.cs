namespace WhatHuh.Core.Models;

/// <summary>A word and when it's said.</summary>
/// <param name="End">When it stops, or null from a model that only tells when words begin.</param>
public readonly record struct SpokenWord(string Text, TimeSpan Start, TimeSpan? End = null)
{
    private static readonly TimeSpan UsualLength = TimeSpan.FromSeconds(0.6);
    private static readonly TimeSpan Linger = TimeSpan.FromSeconds(0.3);
    private static readonly TimeSpan Longest = TimeSpan.FromSeconds(3);

    /// <summary>When a subtitle ending with this word can go: a moment after it's said, to let it be read.</summary>
    public TimeSpan OffScreen => End is not TimeSpan end ? Start + UsualLength : (end - Start < Longest ? end : Start + Longest) + Linger;
}

public class TranscriptionResult
{
    public int Sequence { get; set; }
    public TimeSpan Start { get; set; }
    public TimeSpan End { get; set; }
    public string Text { get; set; } = string.Empty;

    /// <summary>The words of Text with their times, or empty when the times aren't known.</summary>
    public IReadOnlyList<SpokenWord> Words { get; set; } = [];
}
