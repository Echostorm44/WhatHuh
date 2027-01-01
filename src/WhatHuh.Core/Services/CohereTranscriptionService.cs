using WhatHuh.Core.Models;
using WhatHuh.Speech;

namespace WhatHuh.Core.Services;

/// <summary>Cohere Transcribe 2.</summary>
public sealed class CohereTranscriptionService(string modelPath, string language) : ClipTranscriptionService
{
    private readonly CohereTranscriber Transcriber = new(modelPath);
    private readonly string? Language = CohereTranscriber.FindLanguage(language);

    public override string Runtime => $"CUDA on the {Transcriber.DeviceName}";

    /// <summary>Why Cohere Transcribe can't be used here, or null if it can.</summary>
    public static string? FindProblem(string language) =>
        !IsAuto(language) && CohereTranscriber.FindLanguage(language) == null
            ? $"Cohere Transcribe doesn't know that language ({language}). It knows {string.Join(", ", CohereTranscriber.Languages.Values)}. " +
                "Choose a Whisper model for others."
            : CohereTranscriber.FindProblem();

    private static bool IsAuto(string language) => language.Equals("auto", StringComparison.OrdinalIgnoreCase);

    protected override Transcript Transcribe(float[] samples, CancellationToken cancellationToken)
    {
        var heard = Transcriber.Transcribe(samples, Language, cancellationToken);
        return new([.. heard.Words.Select(w => 
            new SpokenWord(w.Text, TimeSpan.FromSeconds(w.Start), TimeSpan.FromSeconds(w.End)))], heard.IsSpaced);
    }

    public override void Dispose() => Transcriber.Dispose();
}
