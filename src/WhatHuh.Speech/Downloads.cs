using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;

namespace WhatHuh.Speech;

/// <param name="Bytes">How much of the file is wanted, from its start.</param>
internal sealed record Source(string Name, string Url, long Bytes, string Sha256);

/// <summary>Downloads from the models' makers, each pinned to one version and checked.</summary>
internal static class Downloads
{
    /// <summary>Downloads a model that's one file. Only a whole, checked file is ever at <paramref name="path"/>.</summary>
    public static async Task FetchModelAsync(Source source, string path, IProgress<string>? status, IProgress<(long Done, long Total)>? progress, CancellationToken cancel)
    {
        string part = path + ".part";
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        RequireSpace(path, source.Bytes, part);
        await FetchAsync(source, part, status, progress is null ? null : new Whole(progress, source.Bytes), cancel);
        File.Move(part, path, overwrite: true);
    }

    private sealed class Whole(IProgress<(long Done, long Total)> whole, long total) : IProgress<long>
    {
        public void Report(long done) => whole.Report((done, total));
    }

    /// <summary>Throws if the disk can't take <paramref name="bytes"/>, less what earlier tries left in <paramref name="parts"/>.</summary>
    public static void RequireSpace(string path, long bytes, params string[] parts)
    {
        long needed = bytes - parts.Sum(p => File.Exists(p) ? new FileInfo(p).Length : 0);
        long free = new DriveInfo(Path.GetFullPath(path)).AvailableFreeSpace;
        if (free < needed)
        {
            throw new IOException($"This model needs {Units.Bytes(needed)} of free disk space while it downloads. There is {Units.Bytes(free)}.");
        }
    }

    /// <summary>Downloads to <paramref name="path"/>, carrying on where an earlier try stopped.</summary>
    public static async Task FetchAsync(Source source, string path, IProgress<string>? status, IProgress<long>? progress, CancellationToken cancel)
    {
        status?.Report($"Downloading {source.Name}");
        using var client = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        await using (var file = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1 << 20, useAsync: true))
        {
            if (file.Length > source.Bytes)
            {
                file.SetLength(0);
            }
            long have = file.Length;
            file.Position = have;
            if (have < source.Bytes)
            {
                using var request = new HttpRequestMessage(HttpMethod.Get, source.Url);
                request.Headers.Range = new RangeHeaderValue(have, source.Bytes - 1);
                using HttpResponseMessage response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
                response.EnsureSuccessStatusCode();
                if (response.StatusCode != HttpStatusCode.PartialContent)
                {
                    throw new IOException($"The server wouldn't send part of {source.Name}.");
                }
                await using Stream body = await response.Content.ReadAsStreamAsync(cancel);
                byte[] buffer = new byte[1 << 20];
                int read;
                while ((read = await body.ReadAsync(buffer, cancel)) > 0)
                {
                    await file.WriteAsync(buffer.AsMemory(0, read), cancel);
                    have += read;
                    progress?.Report(have);
                }
            }
            if (have != source.Bytes)
            {
                throw new IOException($"The download of {source.Name} stopped early. Try again to carry on from there.");
            }

            status?.Report($"Checking {source.Name}");
            file.Position = 0;
            string hash = Convert.ToHexStringLower(await SHA256.HashDataAsync(file, cancel));
            if (hash == source.Sha256)
            {
                return;
            }
        }
        File.Delete(path);
        throw new InvalidDataException($"The download of {source.Name} was damaged and has been deleted. Please try again.");
    }
}
