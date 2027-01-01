using WhatHuh.Core.Models;
using WhatHuh.Speech;

namespace WhatHuh.Core.Services;

/// <summary>NVIDIA's Canary.</summary>
public sealed class CanaryTranscriptionService(string modelPath) : ClipTranscriptionService
{
    private readonly CanaryTranscriber Transcriber = new(modelPath);

    public override string Runtime => $"CUDA on the {Transcriber.DeviceName}";

    /// <summary>Why Canary can't be used here, or null if it can.</summary>
    public static string? FindProblem(string language) =>
        language.ToLowerInvariant() is not ("auto" or "en" or "english")
            ? "Canary only understands English. Choose another model for other languages."
            : CanaryTranscriber.FindProblem();

    protected override Transcript Transcribe(float[] samples, CancellationToken cancellationToken) =>
        new([.. Transcriber.Transcribe(samples, cancellationToken)
            .Select(w => new SpokenWord(w.Text, TimeSpan.FromSeconds(w.Start)))]);

    public override void Dispose() => Transcriber.Dispose();
}
