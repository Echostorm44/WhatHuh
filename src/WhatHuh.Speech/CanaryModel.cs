using System.Numerics;

namespace WhatHuh.Speech;

/// <summary>
/// Downloads Canary and makes the one file WhatHuh runs: Canary's speech encoder ("ears."), its language model with the
/// speech adapter merged in ("model."), and the half of Granite Speech's encoder that hears characters ("timer."), which
/// says when each word is spoken. Both models come from their makers, pinned to one version and checked.
/// </summary>
public static class CanaryModel
{
    private static readonly Source Canary = new("Canary-Qwen 2.5B",
        "https://huggingface.co/nvidia/canary-qwen-2.5b/resolve/b1469e1bba1cfe140205529c79c434ca47180960/model.safetensors",
        5_119_120_624, "800cb0d099cf655a8887d8b741c3a4afa9891e2b2949870251c4d58c72b59175");

    // Only the start of the file: the encoder comes before the language model.
    private static readonly Source Granite = new("Granite Speech's encoder",
        "https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/cf467f6cc2698739019113bc71739c4663b81d80/model.safetensors",
        879_867_872, "e7b105aeab576baf3fe328477d37784f44f29db48c9a581de9b08868fcdb69ae");

    internal const int TimerLayers = 8;

    public static long DownloadBytes => Canary.Bytes + Granite.Bytes;

    /// <summary>Downloads whatever isn't there yet, carrying on where an earlier try stopped, and writes the model to <paramref name="path"/>.</summary>
    public static async Task DownloadAsync(string path, IProgress<string>? status = null, IProgress<(long Done, long Total)>? progress = null,
        CancellationToken cancel = default)
    {
        string canary = path + ".canary.part", granite = path + ".timer.part", made = path + ".new";
        // Both downloads and the finished model are on the disk together for a moment.
        const long finished = 5_600_000_000;
        Downloads.RequireSpace(path, DownloadBytes + finished, canary, granite);
        await Downloads.FetchAsync(Canary, canary, status, new Part(progress, 0), cancel);
        await Downloads.FetchAsync(Granite, granite, status, new Part(progress, Canary.Bytes), cancel);

        status?.Report("Preparing Canary (once only)");
        try
        {
            await Task.Run(() => Prepare(canary, granite, made, cancel), cancel);
            File.Move(made, path, overwrite: true);
        }
        finally
        {
            File.Delete(made);
        }
        File.Delete(canary);
        File.Delete(granite);
    }

    private sealed class Part(IProgress<(long Done, long Total)>? whole, long before) : IProgress<long>
    {
        public void Report(long done) => whole?.Report((before + done, DownloadBytes));
    }

    private static void Prepare(string canaryPath, string granitePath, string path, CancellationToken cancel)
    {
        using var canary = new ModelFile(canaryPath);
        using var granite = new ModelFile(granitePath);
        var tensors = new List<(string Name, long[] Shape, Func<byte[]> Bytes)>();

        void Copy(ModelFile file, string from, string to) => tensors.Add((to, file.Entries[from].Shape, () => file.ReadBytes(from)));

        Copy(canary, "embed_tokens.weight", "model.embed_tokens.weight");
        const string language = "llm.base_model.model.model.", ears = "perception.";
        foreach (ModelFile.Entry t in canary.Entries.Values)
        {
            if (t.Name.StartsWith(ears) && t.Type == "BF16")
            {
                Copy(canary, t.Name, "ears." + t.Name[ears.Length..]);
            }
            else if (t.Name.StartsWith(language) && !t.Name.Contains(".lora_"))
            {
                string name = "model." + t.Name[language.Length..].Replace(".base_layer", "");
                if (t.Name.Contains(".base_layer"))
                {
                    tensors.Add((name, t.Shape, () => MergeAdapter(canary, t)));
                }
                else
                {
                    Copy(canary, t.Name, name);
                }
            }
        }
        foreach (ModelFile.Entry t in granite.Entries.Values)
        {
            if (t.Type == "BF16" && (t.Name.StartsWith("encoder.input_linear.") || t.Name.StartsWith("encoder.out.") ||
                (t.Name.StartsWith("encoder.layers.") && int.Parse(t.Name.Split('.')[2]) < TimerLayers)))
            {
                Copy(granite, t.Name, "timer." + t.Name["encoder.".Length..]);
            }
        }
        ModelFile.Write(path, tensors, cancel);
    }

    // W + B A x alpha / rank: 256 / 128.
    private static byte[] MergeAdapter(ModelFile file, ModelFile.Entry t)
    {
        const int rank = 128;
        const float scale = 2.0f;
        float[] weight = file.ReadFloats(t.Name);
        float[] a = file.ReadFloats(t.Name.Replace("base_layer", "lora_A.default")), b = file.ReadFloats(t.Name.Replace("base_layer", "lora_B.default"));
        int rows = (int)t.Shape[0], columns = (int)t.Shape[1];
        Parallel.For(0, rows, r =>
        {
            Span<float> row = weight.AsSpan(r * columns, columns);
            for (int k = 0; k < rank; k++)
            {
                AddScaled(a.AsSpan(k * columns, columns), scale * b[r * rank + k], row);
            }
        });
        return ModelFile.Pack(weight);
    }

    private static void AddScaled(ReadOnlySpan<float> x, float by, Span<float> y)
    {
        int i = 0, lanes = Vector<float>.Count;
        var scale = new Vector<float>(by);
        for (; i + lanes <= y.Length; i += lanes)
        {
            (new Vector<float>(x[i..]) * scale + new Vector<float>(y[i..])).CopyTo(y[i..]);
        }
        for (; i < y.Length; i++)
        {
            y[i] += x[i] * by;
        }
    }
}
