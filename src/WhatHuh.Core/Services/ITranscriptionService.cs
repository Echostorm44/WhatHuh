using WhatHuh.Core.Models;

namespace WhatHuh.Core.Services;

/// <summary>A speech model, loaded and ready.</summary>
public interface ITranscriptionService : IDisposable
{
    /// <summary>What it runs on, to show the user.</summary>
    string Runtime { get; }

    /// <param name="chunks">Pieces of the recording, each transcribed on its own.</param>
    IAsyncEnumerable<TranscriptionResult> TranscribeChunksAsync(string audioFilePath, List<SpeechSegment> chunks,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default);
}
