using System.Runtime.InteropServices;

namespace WhatHuh.Speech;

/// <summary>Whisper's weights, one block of VRAM: the matrices as float16, as OpenAI runs them, and the rest float32.</summary>
internal sealed class WhisperWeights : IDisposable
{
    private readonly DeviceMemory memory;
    private readonly Dictionary<string, (long Offset, long Bytes)> parts = [];

    /// <param name="prefix">Which tensors to take. They go by the rest of their names.</param>
    public WhisperWeights(Gpu g, ModelFile file, string prefix)
    {
        ModelFile.Entry[] entries = [.. file.Entries.Values.Where(e => e.Name.StartsWith(prefix))];
        long total = 0;
        foreach (ModelFile.Entry e in entries)
        {
            long bytes = e.Shape.Aggregate(1L, (a, b) => a * b) * (IsPacked(e) ? 2 : sizeof(float));
            parts[e.Name[prefix.Length..]] = (total, bytes);
            total += (bytes + 255) / 256 * 256;
        }
        memory = g.Context.Allocate(total);
        foreach (ModelFile.Entry e in entries)
        {
            Half[] values = file.ReadHalves(e.Name);
            DeviceBuffer buffer = this[e.Name[prefix.Length..]];
            if (IsPacked(e))
            {
                g.Stream.Upload<byte>(MemoryMarshal.AsBytes(values.AsSpan()), buffer);
            }
            else
            {
                g.Stream.Upload<float>(Array.ConvertAll(values, v => (float)v), buffer);
            }
        }
        g.Stream.Synchronize();
    }

    // Positions are added rather than multiplied.
    private static bool IsPacked(ModelFile.Entry e) => e.Shape.Length > 1 && !e.Name.Contains("embed_positions");

    public DeviceBuffer this[string name] => parts.TryGetValue(name, out var p) ? memory.Buffer.Slice(p.Offset, p.Bytes) : throw new KeyNotFoundException(name);

    public void Dispose() => memory.Dispose();
}
