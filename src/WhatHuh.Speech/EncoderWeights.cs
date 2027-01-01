namespace WhatHuh.Speech;

/// <summary>
/// An encoder's weights, one block of VRAM. They come as bfloat16. The large matrices stay so, which halves the memory they take,
/// and are widened as they're multiplied; the rest are float32, for folding other weights into them makes them so.
/// </summary>
internal sealed class EncoderWeights : IDisposable
{
    private const int LeastPacked = 65536;

    private readonly DeviceMemory memory;
    private readonly Dictionary<string, (long Offset, long Bytes)> parts = [];

    /// <param name="wide">A large matrix that isn't multiplied by, so has to be float32.</param>
    public EncoderWeights(Gpu g, Dictionary<string, float[]> host, Func<string, bool>? wide = null)
    {
        long total = 0;
        foreach ((string name, float[] values) in host)
        {
            bool packed = values.Length >= LeastPacked && wide?.Invoke(name) != true;
            long bytes = values.Length * (packed ? sizeof(ushort) : (long)sizeof(float));
            parts[name] = (total, bytes);
            total += (bytes + 255) / 256 * 256;
        }
        memory = g.Context.Allocate(total);
        foreach ((string name, float[] values) in host)
        {
            DeviceBuffer buffer = this[name];
            if (buffer.Bytes == values.Length * (long)sizeof(float))
            {
                g.Stream.Upload<float>(values, buffer);
            }
            else
            {
                g.Stream.Upload<byte>(ModelFile.Pack(values), buffer);
            }
        }
        g.Stream.Synchronize();
    }

    public DeviceBuffer this[string name] => parts.TryGetValue(name, out var p) ? memory.Buffer.Slice(p.Offset, p.Bytes) : throw new KeyNotFoundException(name);

    public void Dispose() => memory.Dispose();

    /// <summary>Every tensor whose name starts with <paramref name="prefix"/>, under the rest of its name. Counters left over from training aren't weights.</summary>
    public static Dictionary<string, float[]> Read(ModelFile file, string prefix) =>
        file.Entries.Values.Where(e => e.Type != "I64" && e.Name.StartsWith(prefix)).Select(e => e.Name).ToDictionary(name => name[prefix.Length..], file.ReadFloats);

    /// <summary>A convolution's batch norm folded into its depthwise weight and bias (inference: y = a x + c a channel).</summary>
    public static void FoldBatchNorm(Dictionary<string, float[]> host, string conv, string norm)
    {
        float[] w = host[conv + ".weight"], scale = host[norm + ".weight"], shift = host[norm + ".bias"], mean = host[norm + ".running_mean"], variance = host[norm + ".running_var"];
        float[] bias = host.TryGetValue(conv + ".bias", out float[]? own) ? own : new float[scale.Length];
        int taps = w.Length / scale.Length;
        for (int c = 0; c < scale.Length; c++)
        {
            float a = scale[c] / MathF.Sqrt(variance[c] + 1e-5f);
            for (int k = 0; k < taps; k++) w[c * taps + k] *= a;
            bias[c] = (bias[c] - mean[c]) * a + shift[c];
        }
        host[conv + ".bias"] = bias;
        foreach (string part in (string[])[".weight", ".bias", ".running_mean", ".running_var"]) host.Remove(norm + part);
    }

    public static void Halve(float[] values)
    {
        for (int i = 0; i < values.Length; i++) values[i] *= 0.5f;
    }
}
