using MediaKernel.Core;
using MediaKernel.Core.Audio;
using MediaKernel.Core.Demuxers;

namespace WhatHuh.Core.Services;

/// <summary>Reads the sound of a video or audio file with MediaKernel.</summary>
public static class SoundReader
{
    /// <returns>The sound, and what the user should know about it, if anything.</returns>
    /// <exception cref="InvalidOperationException">There's no sound in the file that can be read.</exception>
    public static async Task<(Recording Recording, string? Note)> ReadAsync(
        string path, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        string? problem = null;
        foreach (var track in FindTracks(path))
        {
            var recording = new Recording();
            short[] rounded = [];
            var result = await Soundtrack.DecodeAsync(path, (samples, _) =>
            {
                if (rounded.Length < samples.Length)
                {
                    rounded = new short[samples.Length];
                }
                Soundtrack.ToPcm16(samples, rounded);
                recording.Add(rounded.AsSpan(0, samples.Length));
            }, SoundtrackOptions.Speech with { AudioTrack = track }, progress, cancellationToken);

            if (result.Ending == AudioLoudnessEnding.Whole)
            {
                return (recording, problem == null ? null : $"Used another soundtrack of the file. {problem}");
            }
            if (recording.Length > 0)
            {
                return (recording, $"Some of the sound is missing. {result.Reason}");
            }
            problem ??= result.Reason;
        }
        throw new InvalidOperationException($"Can't read the sound of {Path.GetFileName(path)}. {problem}");
    }

    /// <summary>
    /// The soundtracks to try, best first: the one a player would choose, then the others in the same language, which are often
    /// the same sound in an older format. Another language would give the wrong subtitles.
    /// </summary>
    private static List<int> FindTracks(string path)
    {
        List<DemuxerTrackInfo> tracks;
        try
        {
            using var file = DecodePipeline.Open(path, new DecodePipelineOptions { MetadataOnly = true });
            tracks = [.. file.Tracks.Where(t => t.TrackType == DemuxerTrackType.Audio)];
        }
        catch (Exception e) when (e is not (IOException or UnauthorizedAccessException) || e is EndOfStreamException)
        {
            // Decoding it says what's wrong
            return [0];
        }

        if (tracks.Count == 0)
        {
            return [0];
        }

        var ranked = tracks
            .OrderByDescending(t => t.IsDefault)
            .ThenByDescending(t => t.ChannelCount)
            .ToList();
        var best = ranked[0];
        return [.. ranked
            .Where(t => t == best || (t.Language == best.Language && !IsCommentary(t)))
            .Select(t => tracks.IndexOf(t))];
    }

    private static bool IsCommentary(DemuxerTrackInfo track) =>
        track.Name?.Contains("comment", StringComparison.OrdinalIgnoreCase) == true;
}
