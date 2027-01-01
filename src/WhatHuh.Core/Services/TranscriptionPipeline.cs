using WhatHuh.Core.Models;
using WhatHuh.Core.Services.SileroVad;

namespace WhatHuh.Core.Services;

public class TranscriptionPipeline : IDisposable
{
    private readonly TranscriptionPipelineOptions Options;
    private ITranscriptionService? Transcriber;
    private SileroVadDetector? VadDetector;

    public TranscriptionPipeline(TranscriptionPipelineOptions options)
    {
        Options = options;
    }

    public void Dispose()
    {
        Transcriber?.Dispose();
        GC.SuppressFinalize(this);
    }

    /// <summary>What the loaded model runs on.</summary>
    public string Runtime => Transcriber?.Runtime ?? "Unknown";

    public async Task InitializeAsync(IProgress<string>? status = null, CancellationToken cancellationToken = default)
    {
        status?.Report("Checking dependencies...");

        if (!DependencyChecker.IsFfmpegAvailable())
        {
            throw new InvalidOperationException(
                "FFmpeg is required but not found. Please install FFmpeg and ensure it's in your PATH.");
        }

        if (DependencyChecker.FindModelProblem(Options.Model, Options.Language) is string problem)
        {
            throw new InvalidOperationException(problem);
        }

        if (!Options.Model.IsDownloaded)
        {
            await DependencyChecker.DownloadModelAsync(Options.Model, status, null, cancellationToken);
        }

        cancellationToken.ThrowIfCancellationRequested();

        status?.Report($"Loading {Options.Model.DisplayName}...");
        Transcriber = Options.Model.Engine == SpeechEngine.Cohere
            ? new CohereTranscriptionService(Options.Model.FilePath, Options.Language)
            : new WhisperTranscriptionService(Options.Model.FilePath, Options.Model.Whisper!, Options.Language, Options.BeamSize);
        status?.Report($"Model loaded (Runtime: {Transcriber.Runtime})");

        if (Options.UseVad)
        {
            if (!DependencyChecker.IsSileroVadModelAvailable)
            {
                await DependencyChecker.DownloadSileroVadModelAsync(status, null, cancellationToken);
            }

            cancellationToken.ThrowIfCancellationRequested();

            status?.Report("Loading VAD model...");
            VadDetector = new SileroVadDetector(DependencyChecker.SileroVadModelPath);
        }

        status?.Report("Initialization complete");
    }

    public async Task ProcessVideoAsync(
        string videoPath,
        string outputSrtPath,
        IProgress<string>? status = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        if (Transcriber == null)
        {
            throw new InvalidOperationException(
                "Pipeline not initialized. Call InitializeAsync first.");
        }

        var fileName = Path.GetFileName(videoPath);
        var tempAudioPath = Path.Combine(Path.GetTempPath(), 
            $"whathuh_{Guid.NewGuid()}.pcm");
        var shortName = videoPath.Length > 50 ? $"{videoPath[..47]}..."
                : videoPath;
        try
        {
            status?.Report($"Extracting audio: {shortName}");
            progress?.Report(0);
            if (Options.UseAudioFilter)
            {
                await AudioPreprocessor.ExtractAndPreprocessAudioAsync(videoPath, 
                    tempAudioPath, null, progress, cancellationToken);
            }
            else
            {
                await AudioPreprocessor.ExtractRawAudioAsync(videoPath, 
                    tempAudioPath, null, progress, cancellationToken);
            }

            using var recording = new Recording(tempAudioPath);

            List<SpeechSegment>? speechSegments = null;
            if (Options.UseVad && VadDetector != null)
            {
                status?.Report("Detecting speech segments...");
                progress?.Report(0);
                speechSegments = VadDetector.GetSpeechSegments(recording, 
                    progress, cancellationToken);
                status?.Report($"Found {speechSegments.Count} speech segments");
            }

            status?.Report("Transcribing audio...");
            progress?.Report(0);
            var results = new List<TranscriptionResult>();

            var chunks = AudioChunker.Split(recording, cancellationToken);
            await foreach (var result in Transcriber.TranscribeChunksAsync(
                recording, chunks, progress, cancellationToken))
            {
                results.Add(result);
            }

            results = SubtitleCleaner.Clean(results, speechSegments);

            status?.Report("Writing subtitle file...");
            progress?.Report(0);
            await Utilities.SrtWriter.WriteAsync(outputSrtPath, results);
            progress?.Report(1.0);

            status?.Report($"Completed: {fileName}");
        }
        finally
        {
            if (File.Exists(tempAudioPath))
            {
                File.Delete(tempAudioPath);
            }
        }
    }

    public async Task ProcessBatchAsync(
        IEnumerable<string> videoPaths,
        IProgress<string>? status = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var videos = videoPaths.ToList();

        for (int i = 0;i < videos.Count;i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var videoPath = videos[i];
            var videoDir = Path.GetDirectoryName(videoPath)!;
            var videoName = Path.GetFileNameWithoutExtension(videoPath);
            var srtPath = Path.Combine(videoDir, $"{videoName}.srt");

            var batchStatus = new Progress<string>(msg =>
            {
                status?.Report($"[{i + 1}/{videos.Count}] {msg}");
            });

            await ProcessVideoAsync(videoPath, srtPath, batchStatus, progress, cancellationToken);
        }
    }
}
