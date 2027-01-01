using System.IO.Compression;
using System.Text;

namespace WhatHuh.Speech;

/// <summary>
/// Whisper's vocabulary. First the pieces of text, each a few bytes, then the special tokens, then 1501 times from 0 to 30 seconds.
/// Only the later sizes have 100 languages, and the English-only ones have their own pieces.
/// </summary>
internal sealed class WhisperTokenizer
{
    public const double SecondsPerTime = 0.02;
    private const int Times = 1501, Tasks = 6, EnglishVocabulary = 51864;

    private readonly byte[][] pieces;

    /// <summary>Whether it knows other languages than English.</summary>
    public bool IsMultilingual { get; }

    public int End { get; }
    public int Start { get; }
    public int Languages { get; }
    public int Transcribe { get; }
    public int Previous { get; }
    public int NoSpeech { get; }
    public int NoTimes { get; }
    public int FirstTime { get; }

    public WhisperTokenizer(int vocabulary)
    {
        IsMultilingual = vocabulary > EnglishVocabulary;
        string resource = IsMultilingual ? "whisper-tokens.gz" : "whisper-english-tokens.gz";
        using Stream compressed = typeof(WhisperTokenizer).Assembly.GetManifestResourceStream(resource)
            ?? throw new InvalidOperationException("This build of WhatHuh is missing Whisper's vocabulary.");
        using var all = new MemoryStream();
        using (var unzipped = new GZipStream(compressed, CompressionMode.Decompress))
        {
            unzipped.CopyTo(all);
        }
        // Each is its length and then its bytes.
        var read = new List<byte[]>();
        ReadOnlySpan<byte> rest = all.GetBuffer().AsSpan(0, (int)all.Length);
        while (rest.Length > 0)
        {
            read.Add(rest.Slice(1, rest[0]).ToArray());
            rest = rest[(1 + rest[0])..];
        }
        pieces = [.. read];

        End = pieces.Length;
        Start = End + 1;
        FirstTime = vocabulary - Times;
        Languages = FirstTime - Tasks - (Start + 1);
        int tasks = FirstTime - Tasks;
        (Transcribe, Previous, NoSpeech, NoTimes) = (tasks + 1, tasks + 3, tasks + 4, tasks + 5);
    }

    /// <summary>The token for a language, or null if this size doesn't know it.</summary>
    public int? Language(int index) => index < Languages ? Start + 1 + index : null;

    public bool IsText(int token) => token < End;

    public bool IsTime(int token) => token >= FirstTime;

    public double Seconds(int time) => (time - FirstTime) * SecondsPerTime;

    public bool StartsWord(int token) => pieces[token] is [(byte)' ', ..];

    /// <summary>The text of some tokens. A character can be spread over several, and only part of one is '\uFFFD'.</summary>
    public string Decode(IEnumerable<int> tokens) => Encoding.UTF8.GetString([.. tokens.Where(IsText).SelectMany(t => pieces[t])]);
}
