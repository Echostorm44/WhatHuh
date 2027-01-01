using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace WhatHuh.Speech;

/// <summary>A safetensors file: a JSON header saying where each tensor is, then the tensors.</summary>
internal sealed class ModelFile : IDisposable
{
    public sealed record Entry(string Name, string Type, long[] Shape, long Offset, long Bytes);

    private readonly FileStream stream;

    public IReadOnlyDictionary<string, Entry> Entries { get; }

    public ModelFile(string path)
    {
        stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16);
        try
        {
            Entries = ReadHeader(stream, out _);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    /// <summary>The header. Offsets count from the start of the file, which may hold only the first part of it.</summary>
    public static Dictionary<string, Entry> ReadHeader(Stream stream, out long dataStart)
    {
        Span<byte> size = stackalloc byte[8];
        stream.ReadExactly(size);
        long length = BinaryPrimitives.ReadInt64LittleEndian(size);
        if (length is <= 0 or > 100_000_000)
        {
            throw new InvalidDataException("The model file is damaged: its header makes no sense.");
        }
        byte[] json = new byte[length];
        stream.ReadExactly(json);
        dataStart = 8 + length;

        var entries = new Dictionary<string, Entry>();
        using JsonDocument document = JsonDocument.Parse(json);
        foreach (JsonProperty p in document.RootElement.EnumerateObject())
        {
            if (p.Name == "__metadata__")
            {
                continue;
            }
            long[] shape = [.. p.Value.GetProperty("shape").EnumerateArray().Select(d => d.GetInt64())];
            JsonElement offsets = p.Value.GetProperty("data_offsets");
            long from = offsets[0].GetInt64(), to = offsets[1].GetInt64();
            entries[p.Name] = new Entry(p.Name, p.Value.GetProperty("dtype").GetString()!, shape, dataStart + from, to - from);
        }
        return entries;
    }

    public byte[] ReadBytes(string name)
    {
        Entry entry = Entries[name];
        byte[] bytes = new byte[entry.Bytes];
        stream.Position = entry.Offset;
        stream.ReadExactly(bytes);
        return bytes;
    }

    /// <summary>A bfloat16 tensor's values.</summary>
    public float[] ReadFloats(string name)
    {
        if (Entries[name].Type != "BF16")
        {
            throw new InvalidDataException($"{name} is {Entries[name].Type}, not BF16.");
        }
        byte[] raw = ReadBytes(name);
        float[] values = new float[raw.Length / 2];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2)) << 16);
        }
        return values;
    }

    /// <summary>Values as bfloat16, rounded to the nearest, ties to even.</summary>
    public static byte[] Pack(float[] values)
    {
        byte[] bytes = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(values[i]), kept = bits >> 16, rest = bits & 0xFFFF;
            bool up = rest > 0x8000 || (rest == 0x8000 && (kept & 1) == 1);
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2), (ushort)(up ? kept + 1 : kept));
        }
        return bytes;
    }

    /// <summary>Writes bfloat16 tensors one at a time, so the whole model is never in memory.</summary>
    public static void Write(string path, IReadOnlyList<(string Name, long[] Shape, Func<byte[]> Bytes)> tensors,
        CancellationToken cancel)
    {
        var header = new StringBuilder("{");
        long total = 0;
        foreach ((string name, long[] shape, _) in tensors)
        {
            long bytes = shape.Aggregate(2L, (product, d) => product * d);
            header.Append(total == 0 ? "" : ",").Append($"\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{total},{total + bytes}]}}");
            total += bytes;
        }
        header.Append('}');
        while (header.Length % 8 != 0)
        {
            header.Append(' ');
        }

        using var output = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        Span<byte> size = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(size, header.Length);
        output.Write(size);
        output.Write(Encoding.ASCII.GetBytes(header.ToString()));
        foreach ((string name, long[] shape, Func<byte[]> read) in tensors)
        {
            cancel.ThrowIfCancellationRequested();
            byte[] bytes = read();
            if (bytes.Length != shape.Aggregate(2L, (product, d) => product * d))
            {
                throw new InvalidDataException($"{name} isn't the size its shape says.");
            }
            output.Write(bytes);
        }
    }

    public void Dispose() => stream.Dispose();
}
