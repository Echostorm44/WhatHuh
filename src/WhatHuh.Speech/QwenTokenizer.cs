using System.IO.Compression;
using System.Text;

namespace WhatHuh.Speech;

/// <summary>
/// Turns the language model's tokens into text (Qwen's byte-level BPE). The merge list is embedded in the app and the
/// vocabulary follows from it: the 256 byte symbols, printable ones first, then one entry per merge.
/// </summary>
internal sealed class QwenTokenizer
{
    public const int EndOfText = 151643;
    public const int ImEnd = 151645;

    private readonly Dictionary<int, string> symbols = [];
    private readonly Dictionary<char, byte> byteOf = [];

    public QwenTokenizer()
    {
        var byteSymbols = new char[256];
        var printable = new List<int>();
        printable.AddRange(Enumerable.Range('!', '~' - '!' + 1));
        printable.AddRange(Enumerable.Range('¡', '¬' - '¡' + 1));
        printable.AddRange(Enumerable.Range('®', 'ÿ' - '®' + 1));
        var order = new List<int>(printable);
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!printable.Contains(b))
            {
                order.Add(b);
                byteSymbols[b] = (char)(256 + extra++);
            }
            else
            {
                byteSymbols[b] = (char)b;
            }
        }
        foreach (int b in order)
        {
            symbols[symbols.Count] = byteSymbols[b].ToString();
        }
        using Stream compressed = typeof(QwenTokenizer).Assembly.GetManifestResourceStream("qwen-merges.txt.gz")
            ?? throw new InvalidOperationException("This build of WhatHuh is missing Canary's vocabulary.");
        using var reader = new StreamReader(new GZipStream(compressed, CompressionMode.Decompress), Encoding.UTF8);
        reader.ReadLine(); // "#version: 0.2"
        while (reader.ReadLine() is { } line)
        {
            int space = line.IndexOf(' ');
            if (space <= 0)
            {
                continue;
            }
            string left = line[..space], right = line[(space + 1)..];
            symbols[symbols.Count] = left + right;
        }
        if (symbols.Count != EndOfText)
        {
            throw new InvalidOperationException($"The Qwen tokenizer built {symbols.Count} entries instead of {EndOfText}. This build is broken.");
        }
        for (int b = 0; b < 256; b++)
        {
            byteOf[byteSymbols[b]] = (byte)b;
        }
    }

    /// <summary>The text <paramref name="ids"/> spell, special tokens left out.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            if (id >= EndOfText || !symbols.TryGetValue(id, out string? symbol))
            {
                continue;
            }
            foreach (char c in symbol)
            {
                bytes.Add(byteOf[c]);
            }
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }
}
