using System.Diagnostics;
using WhatHuh.Speech;
using WhatHuh.Core.Models;

namespace WhatHuh.Core.Services;

public static class DependencyChecker
{
    private const string SileroVadModelFileName = "silero_vad.onnx";

    public static bool IsFfmpegAvailable()
    {
        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = "ffmpeg",
                Arguments = "-version",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            using var process = Process.Start(startInfo);
            process?.WaitForExit(5000);
            return process?.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    public static string SileroVadModelPath => ModelFolder.GetPath(SileroVadModelFileName);

    public static bool IsSileroVadModelAvailable => ModelFolder.Has(SileroVadModelFileName);

    /// <summary>Downloads Silero VAD, or throws saying why it couldn't.</summary>
    public static Task DownloadSileroVadModelAsync(IProgress<string>? status = null, 
        IProgress<(long Downloaded, long Total)>? progress = null, CancellationToken cancellationToken = default) =>
        SileroModel.DownloadAsync(SileroVadModelPath, status, progress, cancellationToken);

    /// <summary>Why the chosen model can't be used here, or null if it can.</summary>
    public static string? FindModelProblem(WhisperModelOption model, string language = "auto") =>
        model.Engine == SpeechEngine.Cohere ? CohereTranscriptionService.FindProblem(language) : WhisperTranscriptionService.FindProblem(language);

    /// <summary>Downloads a model, or throws saying why it couldn't.</summary>
    public static Task DownloadModelAsync(WhisperModelOption model, IProgress<string>? status = null,
        IProgress<(long Downloaded, long Total)>? progress = null, CancellationToken cancellationToken = default)
    {
        return model.Engine == SpeechEngine.Cohere
            ? CohereModel.DownloadAsync(model.FilePath, status, progress, cancellationToken)
            : model.Whisper!.DownloadAsync(model.FilePath, status, progress, cancellationToken);
    }
}
