namespace WhatHuh.Core.Models;

/// <summary>A word and when it begins.</summary>
public readonly record struct SpokenWord(string Text, TimeSpan Start);

public class TranscriptionResult
{
    public int Sequence { get; set; }
    public TimeSpan Start { get; set; }
    public TimeSpan End { get; set; }
    public string Text { get; set; } = string.Empty;

    /// <summary>The words of Text with their times, or empty when the times aren't known.</summary>
    public IReadOnlyList<SpokenWord> Words { get; set; } = [];
}
