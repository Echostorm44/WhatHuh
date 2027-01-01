using WhatHuh.Core.Models;
using WhatHuh.Core.Services.SileroVad;

namespace WhatHuh.Core.Services;

public class TranscriptionPipeline : IDisposable
{
    private readonly TranscriptionPipelineOptions Options;
    private ITranscriptionService? Transcriber;
    private SileroVadDetector? VadDetector;
    private LlmRefinementService? LlmService;

    public TranscriptionPipeline(TranscriptionPipelineOptions options)
    {
        Options = options;
    }

    public void Dispose()
    {
        Transcriber?.Dispose();
        VadDetector?.Dispose();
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

        var modelPath = DependencyChecker.GetWhisperModelPath(Options.AppPath, Options.Model.FileName);
        if (!File.Exists(modelPath))
        {
            await DependencyChecker.DownloadModelAsync(Options.AppPath, Options.Model, status, null, cancellationToken);
        }

        cancellationToken.ThrowIfCancellationRequested();

        status?.Report($"Loading {Options.Model.DisplayName}...");
        Transcriber = Options.Model.Engine switch
        {
            SpeechEngine.Canary => new CanaryTranscriptionService(modelPath),
            SpeechEngine.Cohere => new CohereTranscriptionService(modelPath, Options.Language),
            _ => new WhisperTranscriptionService(modelPath, Options.Model.EnumType, Options.Language, Options.BeamSize)
        };
        status?.Report($"Model loaded (Runtime: {Transcriber.Runtime})");

        if (Options.UseVad)
        {
            var vadModelPath = DependencyChecker.GetSileroVadModelPath(
                Options.AppPath);
            if (!File.Exists(vadModelPath))
            {
                status?.Report("Downloading Silero VAD model...");
                var success = await DependencyChecker.DownloadSileroVadModelAsync(
                    Options.AppPath);
                if (!success)
                {
                    throw new InvalidOperationException(
                        "Failed to download Silero VAD model");
                }
            }

            cancellationToken.ThrowIfCancellationRequested();

            status?.Report("Loading VAD model...");
            VadDetector = new SileroVadDetector(vadModelPath);
        }

        if (Options.UseLlmRefinement)
        {
            if (!await LlmRefinementService.IsAvailableAsync())
            {
                throw new InvalidOperationException(
                    "Ollama is not running. Please start Ollama to use LLM refinement.");
            }

            // Check if model exists, if not, pull it
            if (!await LlmRefinementService.IsModelAvailableAsync(Options.LlmModel))
            {
                status?.Report($"Pulling LLM model: {Options.LlmModel}...");
                var pullProgress = new Progress<string>(msg => status?.Report($"Pulling {Options.LlmModel}: {msg}"));
                await LlmRefinementService.PullModelAsync(Options.LlmModel, pullProgress, cancellationToken);
            }

            LlmService = new LlmRefinementService(Options.LlmModel);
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
        var tempWavPath = Path.Combine(Path.GetTempPath(), 
            $"whathuh_{Guid.NewGuid()}.wav");
        var shortName = videoPath.Length > 50 ? $"{videoPath[..47]}..."
                : videoPath;
        try
        {
            status?.Report($"Extracting audio: {shortName}");
            progress?.Report(0);
            if (Options.UseAudioFilter)
            {
                await AudioPreprocessor.ExtractAndPreprocessAudioAsync(videoPath, 
                    tempWavPath, null, progress, cancellationToken);
            }
            else
            {
                await AudioPreprocessor.ExtractRawAudioAsync(videoPath, 
                    tempWavPath, null, progress, cancellationToken);
            }

            List<SpeechSegment>? speechSegments = null;
            if (Options.UseVad && VadDetector != null)
            {
                status?.Report("Detecting speech segments...");
                progress?.Report(0);
                speechSegments = VadDetector.GetSpeechSegments(tempWavPath, 
                    progress, cancellationToken);
                status?.Report($"Found {speechSegments.Count} speech segments");
            }

            status?.Report("Transcribing audio...");
            progress?.Report(0);
            var results = new List<TranscriptionResult>();

            var chunks = AudioChunker.Split(tempWavPath, cancellationToken);
            await foreach (var result in Transcriber.TranscribeChunksAsync(
                tempWavPath, chunks, progress, cancellationToken))
            {
                results.Add(result);
            }

            results = SubtitleCleaner.Clean(results, speechSegments);

            if (Options.UseLlmRefinement && LlmService != null && 
                results.Count > 0)
            {
                status?.Report("Refining with LLM...");
                progress?.Report(0);
                results = await LlmService.RefineBatchAsync(results, 25, progress, cancellationToken);
            }

            status?.Report("Writing subtitle file...");
            progress?.Report(0);
            await Utilities.SrtWriter.WriteAsync(outputSrtPath, results);
            progress?.Report(1.0);

            status?.Report($"Completed: {fileName}");
        }
        finally
        {
            if (File.Exists(tempWavPath))
            {
                File.Delete(tempWavPath);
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
