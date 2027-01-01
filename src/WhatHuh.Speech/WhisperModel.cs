namespace WhatHuh.Speech;

/// <summary>A size of Whisper, in OpenAI's own file. WhatHuh runs the file as it is.</summary>
public sealed class WhisperModel
{
    private readonly Source source;

    /// <summary>The attention heads of the writer, (layer, head), that follow along with the speech. OpenAI found them for each size.</summary>
    internal IReadOnlyList<(int Layer, int Head)> TimingHeads { get; }

    public long DownloadBytes => source.Bytes;

    private WhisperModel(string name, string page, string version, long bytes, string sha256, (int, int)[] timingHeads)
    {
        source = new($"Whisper {name}", $"https://huggingface.co/openai/whisper-{page}/resolve/{version}/model.safetensors", bytes, sha256);
        TimingHeads = timingHeads;
    }

    /// <summary>Downloads the model to <paramref name="path"/>, carrying on where an earlier try stopped.</summary>
    public Task DownloadAsync(string path, IProgress<string>? status = null, IProgress<(long Done, long Total)>? progress = null,
        CancellationToken cancel = default) => Downloads.FetchModelAsync(source, path, status, progress, cancel);

    public static WhisperModel Base { get; } = new("base", "base", "e37978b90ca9030d5170a5c07aadb050351a65bb",
        290_403_936, "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b",
        [(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)]);

    public static WhisperModel BaseEnglish { get; } = new("base.en", "base.en", "911407f4214e0e1d82085af863093ec0b66f9cd6",
        290_401_888, "d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5",
        [(3, 3), (4, 7), (5, 1), (5, 5), (5, 7)]);

    public static WhisperModel Small { get; } = new("small", "small", "973afd24965f72e36ca33b3055d56a652f456b4d",
        966_995_080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
        [(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)]);

    public static WhisperModel SmallEnglish { get; } = new("small.en", "small.en", "e8727524f962ee844a7319d92be39ac1bd25655a",
        966_992_008, "6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066",
        [(6, 6), (7, 0), (7, 3), (7, 8), (8, 2), (8, 5), (8, 7), (9, 0), (9, 4), (9, 8), (9, 10), (10, 0),
            (10, 1), (10, 2), (10, 3), (10, 6), (10, 11), (11, 2), (11, 4)]);

    public static WhisperModel Medium { get; } = new("medium", "medium", "abdf7c39ab9d0397620ccaea8974cc764cd0953e",
        3_055_544_304, "62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28",
        [(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)]);

    public static WhisperModel MediumEnglish { get; } = new("medium.en", "medium.en", "2e98eb6279edf5095af0c8dedb36bdec0acd172b",
        3_055_540_208, "8f731340f569588236c21f794c33e83b7cc5a297511d2bdc30117ea969004311",
        [(11, 4), (14, 1), (14, 12), (14, 14), (15, 4), (16, 0), (16, 4), (16, 9), (17, 12), (17, 14), (18, 7), (18, 10),
            (18, 15), (20, 0), (20, 3), (20, 9), (20, 14), (21, 12)]);

    public static WhisperModel LargeV1 { get; } = new("large-v1", "large", "4ef9b41f0d4fe232daafdb5f76bb1dd8b23e01d7",
        6_173_370_152, "27d753181b54178da228555dbc57fe639f6624ca470d83d35e500b22df0ab7e6",
        [(9, 19), (11, 2), (11, 4), (11, 17), (22, 7), (22, 11), (22, 17), (23, 2), (23, 15)]);

    public static WhisperModel LargeV2 { get; } = new("large-v2", "large-v2", "ae4642769ce2ad8fc292556ccea8e901f1530655",
        6_173_370_152, "57a1ba2a82c093cabff2541409ae778c97145378b9ddfa722763cb1cb8f9020b",
        [(10, 12), (13, 17), (16, 11), (16, 12), (16, 13), (17, 15), (17, 16), (18, 4), (18, 11), (18, 19), (19, 11), (21, 2),
            (21, 3), (22, 3), (22, 9), (22, 12), (23, 5), (23, 7), (23, 13), (25, 5), (26, 1), (26, 12), (27, 15)]);

    public static WhisperModel LargeV3 { get; } = new("large-v3", "large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1",
        3_087_130_976, "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95",
        [(7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6)]);
}
