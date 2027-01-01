using WhatHuh.Core.Services;
using WhatHuh.Speech;

namespace WhatHuh.Core.Models;

public enum SpeechEngine
{
    Whisper,
    Cohere,
}

/// <summary>A speech model to choose from: Cohere Transcribe or a size of Whisper.</summary>
public class WhisperModelOption
{
    public SpeechEngine Engine { get; set; }

    /// <summary>Which Whisper, if it's Whisper.</summary>
    public WhisperModel? Whisper { get; set; }
    public string DisplayName { get; set; } = string.Empty;
    public string FileName { get; set; } = string.Empty;
    public long ExpectedSizeBytes { get; set; }

    /// <summary>Where it is, or where it goes once it's downloaded.</summary>
    public string FilePath => ModelFolder.GetPath(FileName);

    public bool IsDownloaded => ModelFolder.Has(FileName);

    public static List<WhisperModelOption> GetDefaultOptions() =>
    [
        new WhisperModelOption { Whisper = WhisperModel.Base, DisplayName = "Base", FileName = "whisper-base.safetensors", ExpectedSizeBytes = WhisperModel.Base.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.BaseEnglish, DisplayName = "Base English Only", FileName = "whisper-base.en.safetensors", ExpectedSizeBytes = WhisperModel.BaseEnglish.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.Small, DisplayName = "Small", FileName = "whisper-small.safetensors", ExpectedSizeBytes = WhisperModel.Small.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.SmallEnglish, DisplayName = "Small English Only", FileName = "whisper-small.en.safetensors", ExpectedSizeBytes = WhisperModel.SmallEnglish.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.Medium, DisplayName = "Medium", FileName = "whisper-medium.safetensors", ExpectedSizeBytes = WhisperModel.Medium.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.MediumEnglish, DisplayName = "Medium English Only", FileName = "whisper-medium.en.safetensors", ExpectedSizeBytes = WhisperModel.MediumEnglish.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.LargeV1, DisplayName = "Large v1", FileName = "whisper-large-v1.safetensors", ExpectedSizeBytes = WhisperModel.LargeV1.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.LargeV2, DisplayName = "Large v2", FileName = "whisper-large-v2.safetensors", ExpectedSizeBytes = WhisperModel.LargeV2.DownloadBytes },
        new WhisperModelOption { Whisper = WhisperModel.LargeV3, DisplayName = "Large v3", FileName = "whisper-large-v3.safetensors", ExpectedSizeBytes = WhisperModel.LargeV3.DownloadBytes },
        new WhisperModelOption { Engine = SpeechEngine.Cohere, DisplayName = "Cohere Transcribe 2 (most accurate)", FileName = "cohere-transcribe-2.0.safetensors", ExpectedSizeBytes = CohereModel.DownloadBytes },
    ];
}
