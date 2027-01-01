namespace WhatHuh.Speech;

/// <summary>Downloads Cohere Transcribe 2 from its maker. WhatHuh runs the file as it is.</summary>
public static class CohereModel
{
    private static readonly Source Cohere = new("Cohere Transcribe 2",
        "https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/e7a14c47621a0b2f905fe22e42f601ac0e218201/model.safetensors",
        4_294_823_566, "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30");

    public static long DownloadBytes => Cohere.Bytes;

    /// <summary>Downloads the model to <paramref name="path"/>, carrying on where an earlier try stopped.</summary>
    public static async Task DownloadAsync(string path, IProgress<string>? status = null, IProgress<(long Done, long Total)>? progress = null,
        CancellationToken cancel = default)
    {
        string part = path + ".part";
        Downloads.RequireSpace(path, Cohere.Bytes, part);
        await Downloads.FetchAsync(Cohere, part, status, new Whole(progress), cancel);
        File.Move(part, path, overwrite: true);
    }

    private sealed class Whole(IProgress<(long Done, long Total)>? whole) : IProgress<long>
    {
        public void Report(long done) => whole?.Report((done, DownloadBytes));
    }
}
