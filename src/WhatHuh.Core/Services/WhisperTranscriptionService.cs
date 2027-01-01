using System.Runtime.CompilerServices;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using WhatHuh.Core.Models;
using Whisper.net;
using Whisper.net.Ggml;
using Whisper.net.LibraryLoader;

namespace WhatHuh.Core.Services;

public class WhisperTranscriptionService : IDisposable
{
    private readonly WhisperFactory Factory;
    private readonly string Language;
    private readonly int BeamSize;
    private readonly bool HasWordTimes;

    // A word's time is when it begins, so the last one needs room to be said
    public static readonly TimeSpan LastWordLength = TimeSpan.FromSeconds(0.6);

    public static string LoadedRuntime { get; private set; } = "Unknown";

    static WhisperTranscriptionService()
    {
        RuntimeOptions.RuntimeLibraryOrder = 
        [
            RuntimeLibrary.Cuda,
            RuntimeLibrary.Vulkan,
            RuntimeLibrary.CoreML,
            RuntimeLibrary.OpenVino,
            RuntimeLibrary.Cpu,
            RuntimeLibrary.CpuNoAvx
        ];
    }

    public WhisperTranscriptionService(string modelPath, GgmlType modelType, 
        string language = "auto", int beamSize = 1)
    {
        // Word times come from the model's own attention, which flash attention doesn't keep.
        var heads = GetAlignmentHeads(modelType);
        HasWordTimes = heads != WhisperAlignmentHeadsPreset.None;
        Factory = WhisperFactory.FromPath(modelPath, new WhisperFactoryOptions
        {
            UseDtwTimeStamps = HasWordTimes,
            HeadsPreset = heads,
            UseFlashAttention = !HasWordTimes
        });
        LoadedRuntime = RuntimeOptions.LoadedLibrary?.ToString() ?? "Unknown";
        Language = language;
        BeamSize = beamSize;
    }

    public void Dispose()
    {
        Factory.Dispose();
        GC.SuppressFinalize(this);
    }

    public async IAsyncEnumerable<TranscriptionResult> TranscribeChunksAsync(
        string audioFilePath,
        List<SpeechSegment> chunks,
        IProgress<double>? progress = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var builder = Factory.CreateBuilder()
            .WithLanguage(Language);

        if (HasWordTimes)
        {
            builder.WithTokenTimestamps();
        }
        if (BeamSize > 1 && 
            builder.WithBeamSearchSamplingStrategy() is BeamSearchSamplingStrategyBuilder beamSearch)
        {
            beamSearch.WithBeamSize(BeamSize);
        }

        using var processor = builder.Build();

        var sequence = 1;
        var totalChunks = chunks.Count;
        var processedChunks = 0;

        foreach (var chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            
            if (chunk.StartSeconds == null || chunk.EndSeconds == null)
            {
                continue;
            }

            using var chunkStream = await ExtractSegmentAsync(audioFilePath, 
                chunk.StartSeconds.Value, 
                chunk.EndSeconds.Value);

            await foreach (var result in processor.ProcessAsync(chunkStream, cancellationToken))
            {
                var offset = TimeSpan.FromSeconds(chunk.StartSeconds.Value);
                var (start, end) = HasWordTimes 
                    ? GetSpokenTimes(result, TimeSpan.FromSeconds(chunk.EndSeconds.Value) - offset) 
                    : (result.Start, result.End);
                yield return new TranscriptionResult
                {
                    Sequence = sequence++,
                    Start = start + offset,
                    End = end + offset,
                    Text = result.Text,
                    Words = HasWordTimes ? GetWords(result, start, end, offset) : []
                };
            }

            processedChunks++;
            progress?.Report((double)processedChunks / totalChunks);
        }
    }

    private static WhisperAlignmentHeadsPreset GetAlignmentHeads(GgmlType modelType) => modelType switch
    {
        GgmlType.Tiny => WhisperAlignmentHeadsPreset.Tiny,
        GgmlType.TinyEn => WhisperAlignmentHeadsPreset.TinyEn,
        GgmlType.Base => WhisperAlignmentHeadsPreset.Base,
        GgmlType.BaseEn => WhisperAlignmentHeadsPreset.BaseEn,
        GgmlType.Small => WhisperAlignmentHeadsPreset.Small,
        GgmlType.SmallEn => WhisperAlignmentHeadsPreset.SmallEn,
        GgmlType.Medium => WhisperAlignmentHeadsPreset.Medium,
        GgmlType.MediumEn => WhisperAlignmentHeadsPreset.MediumEn,
        GgmlType.LargeV1 => WhisperAlignmentHeadsPreset.LargeV1,
        GgmlType.LargeV2 => WhisperAlignmentHeadsPreset.LargeV2,
        GgmlType.LargeV3 => WhisperAlignmentHeadsPreset.LargeV3,
        GgmlType.LargeV3Turbo => WhisperAlignmentHeadsPreset.LargeV3Turbo,
        _ => WhisperAlignmentHeadsPreset.None
    };

    /// <summary>From the first word to the last. Whisper's own times can be seconds out in long audio.</summary>
    private static (TimeSpan Start, TimeSpan End) GetSpokenTimes(SegmentData result, TimeSpan chunkLength)
    {
        long first = -1;
        long last = -1;
        foreach (var token in result.Tokens)
        {
            if (token.DtwTimestamp < 0 || !IsSpoken(token.Text))
            {
                continue;
            }
            if (first < 0)
            {
                first = token.DtwTimestamp;
            }
            last = Math.Max(last, token.DtwTimestamp);
        }

        // In hundredths of a second
        var start = TimeSpan.FromMilliseconds(first * 10);
        if (first < 0 || start >= chunkLength)
        {
            return (result.Start, result.End);
        }

        var end = TimeSpan.FromMilliseconds(last * 10) + LastWordLength;
        return (start, end < chunkLength ? end : chunkLength);
    }

    /// <summary>A token that starts with a space starts a word. Empty if that doesn't give back the text.</summary>
    private static List<SpokenWord> GetWords(SegmentData result, TimeSpan start, TimeSpan end, TimeSpan offset)
    {
        var texts = result.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var times = new List<TimeSpan?>();
        foreach (var token in result.Tokens)
        {
            if (token.Text == null || token.Text.StartsWith("[_") || token.Text.Length == 0)
            {
                continue;
            }
            if (times.Count == 0 || char.IsWhiteSpace(token.Text[0]))
            {
                times.Add(null);
            }
            if (times[^1] == null && token.DtwTimestamp >= 0 && IsSpoken(token.Text))
            {
                times[^1] = TimeSpan.FromMilliseconds(token.DtwTimestamp * 10);
            }
        }

        if (times.Count != texts.Length)
        {
            return [];
        }

        var words = new List<SpokenWord>(texts.Length);
        var previous = start;
        for (int i = 0; i < texts.Length; i++)
        {
            var time = times[i] ?? previous;
            previous = time < previous ? previous : time > end ? end : time;
            words.Add(new SpokenWord(texts[i], previous + offset));
        }
        return words;
    }

    // Not punctuation, nor a marker such as [_TT_500]. Part of a character, as in Japanese, has no readable text.
    private static bool IsSpoken(string? text) =>
        string.IsNullOrEmpty(text) || 
        (!text.StartsWith("[_") && text.Any(c => char.IsLetterOrDigit(c) || c == '\uFFFD'));

    private static async Task<MemoryStream> ExtractSegmentAsync(
        string audioFilePath, float startSeconds, float endSeconds)
    {
        var memoryStream = new MemoryStream();

        await using var fileStream = File.OpenRead(audioFilePath);
        using var reader = new WaveFileReader(fileStream);

        var sampleRate = reader.WaveFormat.SampleRate;
        var blockAlign = reader.WaveFormat.BlockAlign;

        var startPosition = (long)(startSeconds * sampleRate) * blockAlign;
        var endPosition = (long)(endSeconds * sampleRate) * blockAlign;

        // Align to block boundaries
        startPosition = (startPosition / blockAlign) * blockAlign;
        endPosition = (endPosition / blockAlign) * blockAlign;

        reader.Position = startPosition;
        var bytesToRead = (int)(endPosition - startPosition);

        // Ensure we read complete blocks
        bytesToRead = (bytesToRead / blockAlign) * blockAlign;
        if (bytesToRead <= 0)
        {
            bytesToRead = blockAlign;
        }

        var buffer = new byte[bytesToRead];
        var bytesRead = reader.Read(buffer, 0, bytesToRead);

        var tempProvider = new RawSourceWaveStream(new MemoryStream(buffer, 0, bytesRead), reader.WaveFormat);
        var resampler = new WdlResamplingSampleProvider(tempProvider.ToSampleProvider(), 16000);

        WaveFileWriter.WriteWavFileToStream(memoryStream, resampler.ToWaveProvider16());
        memoryStream.Position = 0;

        return memoryStream;
    }

    public static async Task<MemoryStream> ResampleToWhisperFormatAsync(Stream inputStream)
    {
        var wavStream = new MemoryStream();

        await Task.Run(() =>
        {
            using var reader = new WaveFileReader(inputStream);
            var resampler = new WdlResamplingSampleProvider(reader.ToSampleProvider(), 16000);
            WaveFileWriter.WriteWavFileToStream(wavStream, resampler.ToWaveProvider16());
        });

        wavStream.Position = 0;
        return wavStream;
    }
}
