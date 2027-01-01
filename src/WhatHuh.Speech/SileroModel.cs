namespace WhatHuh.Speech;

/// <summary>Downloads Silero VAD, which tells where there's speech, from its maker.</summary>
public static class SileroModel
{
    private static readonly Source Silero = new("Silero VAD",
        "https://raw.githubusercontent.com/snakers4/silero-vad/6478567951ae5c9979ad7b234185b5515f4be7a1/src/silero_vad/data/silero_vad.onnx",
        2_327_524, "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f");

    public static long DownloadBytes => Silero.Bytes;

    /// <summary>Downloads the model to <paramref name="path"/>, carrying on where an earlier try stopped.</summary>
    public static Task DownloadAsync(string path, IProgress<string>? status = null, IProgress<(long Done, long Total)>? progress = null,
        CancellationToken cancel = default) => Downloads.FetchModelAsync(Silero, path, status, progress, cancel);
}
