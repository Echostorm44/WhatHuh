using System.Globalization;
using System.IO.Compression;
using System.Text;
using System.Text.Json;

namespace WhatHuh.Speech;

/// <summary>A SentencePiece-style BPE vocabulary, where "▁" stands for a space and "&lt;0xE2&gt;" for a byte.</summary>
internal sealed class CohereTokenizer
{
    public const char Space = '▁';

    private readonly Dictionary<string, int> ids = [];
    private readonly Dictionary<int, string> pieces = [];
    private readonly Dictionary<(string, string), int> merges = [];
    private readonly HashSet<int> special = [];

    /// <param name="resource">A vocabulary embedded in the app: Hugging Face's tokenizer.json with only its pieces, merges and special tokens.</param>
    public CohereTokenizer(string resource)
    {
        using Stream compressed = typeof(CohereTokenizer).Assembly.GetManifestResourceStream(resource)
            ?? throw new InvalidOperationException("This build of WhatHuh is missing Cohere Transcribe's vocabulary.");
        using JsonDocument document = JsonDocument.Parse(new GZipStream(compressed, CompressionMode.Decompress));
        JsonElement root = document.RootElement;
        int[] order = [.. root.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
        foreach (JsonElement piece in root.GetProperty("pieces").EnumerateArray())
        {
            int id = order.Length > 0 ? order[ids.Count] : ids.Count;
            ids[piece.GetString()!] = id;
            pieces[id] = piece.GetString()!;
        }
        string? left = null;
        foreach (JsonElement part in root.GetProperty("merges").EnumerateArray())
        {
            if (left is null)
            {
                left = part.GetString()!;
                continue;
            }
            merges.TryAdd((left, part.GetString()!), merges.Count);
            left = null;
        }
        foreach (JsonElement id in root.GetProperty("special").EnumerateArray())
        {
            special.Add(id.GetInt32());
        }
    }

    public int this[string piece] => ids[piece];

    /// <summary>Whether a token begins a word.</summary>
    public bool StartsWord(int id) => !special.Contains(id) && pieces[id].StartsWith(Space);

    public int[] Encode(string text)
    {
        string spaced = Space + text.Replace(' ', Space);
        var parts = new List<string>();
        foreach (Rune rune in spaced.EnumerateRunes())
        {
            string piece = rune.ToString();
            if (ids.ContainsKey(piece))
            {
                parts.Add(piece);
            }
            else
            {
                parts.AddRange(Encoding.UTF8.GetBytes(piece).Select(b => $"<0x{b:X2}>"));
            }
        }
        while (true)
        {
            int best = int.MaxValue, at = -1;
            for (int i = 0; i + 1 < parts.Count; i++)
            {
                if (merges.TryGetValue((parts[i], parts[i + 1]), out int rank) && rank < best)
                {
                    (best, at) = (rank, i);
                }
            }
            if (at < 0)
            {
                return [.. parts.Select(p => ids[p])];
            }
            parts[at] += parts[at + 1];
            parts.RemoveAt(at + 1);
        }
    }

    public string Decode(IEnumerable<int> tokens)
    {
        var bytes = new List<byte>();
        foreach (int token in tokens)
        {
            if (special.Contains(token))
            {
                continue;
            }
            string piece = pieces[token];
            if (piece.Length == 6 && piece.StartsWith("<0x") && byte.TryParse(piece.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out byte b))
            {
                bytes.Add(b);
            }
            else
            {
                bytes.AddRange(Encoding.UTF8.GetBytes(piece.Replace(Space, ' ')));
            }
        }
        return Encoding.UTF8.GetString([.. bytes]).Trim();
    }
}
