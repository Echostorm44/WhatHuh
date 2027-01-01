namespace WhatHuh.Speech;

/// <summary>
/// Working memory for a forward pass: VRAM handed out in pieces and handed back as soon as each piece is dead.
/// It's a range of addresses twice the size it may hold, with VRAM mapped in 2 MB granules only where pieces are.
/// A piece goes where the least new VRAM is needed (most often, space already mapped), most tightly otherwise,
/// with neighbours merged on return. When mapping more would raise the pool's peak and enough freed granules
/// lie idle between pieces, the pool waits for the GPU and gives those back first: gaps cost addresses, not VRAM,
/// so what the pool holds tracks what the work has in use however the pieces fall. Work is all on one stream, so a piece can be handed back while the GPU is
/// still using it: anything queued later on the stream runs after the work that used it. Where the driver can't
/// map memory this way, the pool grows in separate segments instead.
/// </summary>
internal sealed class DevicePool : IDisposable
{
    /// <summary>Pieces start on 256-byte boundaries, which suits vector loads and the multiplies' tiles.</summary>
    private const int Alignment = 256;

    /// <summary>The smallest segment a pool without virtual memory adds when it grows.</summary>
    public const long SegmentBytes = 64L << 20;

    private readonly GpuContext gpu;
    private readonly VirtualArena? arena;
    private readonly List<Segment> segments = [];
    private readonly Dictionary<ulong, (Segment Segment, long Offset, long Size)> rented = [];

    public DevicePool(GpuContext gpu, long limit)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);
        this.gpu = gpu;
        Limit = limit;
        if (VirtualArena.Supported(gpu))
        {
            arena = new VirtualArena(gpu, 2 * limit);
            segments.Add(new Segment(arena.Base, arena.Capacity));
        }
    }

    /// <summary>The most this pool will ever hold.</summary>
    public long Limit { get; }

    /// <summary>The most VRAM the pool has held at once, in use or not: at the end, its peak.</summary>
    public long Reserved { get; private set; }

    /// <summary>Freed granules this pool lets lie idle before it would rather wait for the GPU and give them back.</summary>
    internal static long IdleBeforeReclaim { get; set; } = 16L << 20;

    public long InUse { get; private set; }

    public long Peak { get; private set; }

    public DeviceBuffer Rent(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bytes);
        long size = (bytes + Alignment - 1) / Alignment * Alignment;
        if (arena is not null)
        {
            return RentMapped(size, bytes);
        }
        Segment? best = null;
        int bestIndex = -1;
        long bestBytes = long.MaxValue;
        foreach (Segment segment in segments)
        {
            int index = segment.BestFit(size);
            if (index >= 0 && segment.FreeBytes(index) < bestBytes)
            {
                (best, bestIndex, bestBytes) = (segment, index, segment.FreeBytes(index));
            }
        }
        if (best is not null)
        {
            return Hand(best, best.Take(bestIndex, size), size, bytes);
        }

        long segmentBytes = Math.Max(size, SegmentBytes);
        if (Reserved + segmentBytes > Limit)
        {
            segmentBytes = size;
        }
        if (Reserved + segmentBytes > Limit)
        {
            throw new OutOfMemoryException($"This step needs {Units.Bytes(size)} more working memory, but {Units.Bytes(Limit - InUse)} of the {Units.Bytes(Limit)} it may use is free and not in one piece.");
        }
        var memory = gpu.Allocate(segmentBytes);
        var added = new Segment(memory.Buffer.Pointer, segmentBytes, memory);
        segments.Add(added);
        Reserved += segmentBytes;
        return Hand(added, added.Take(added.BestFit(size), size), size, bytes);
    }

    private DeviceBuffer RentMapped(long size, long bytes)
    {
        Segment only = segments[0];
        int index = only.BestFitMapped(size, arena!);
        index = index >= 0 ? index : only.BestFit(size);
        if (index < 0)
        {
            throw new OutOfMemoryException($"This step needs {Units.Bytes(size)} more working memory, but {Units.Bytes(Limit - InUse)} of the {Units.Bytes(Limit)} it may use is free and not in one piece.");
        }
        long offset = only.Take(index, size);
        long missing = arena!.Missing(offset, size);
        if (missing > 0)
        {
            if (arena.Mapped + missing > Reserved && only.IdleMapped(arena) >= IdleBeforeReclaim && !gpu.Capturing)
            {
                // Freed pieces may still be in use by queued work, so everything queued must finish before their VRAM goes.
                // (Never while capturing: freed pieces are what the captured work, not yet run, will use.)
                gpu.Synchronize();
                only.UnmapFree(arena);
                missing = arena.Missing(offset, size);
            }
            if (arena.Mapped + missing > Limit)
            {
                only.Give(offset, size);
                throw new OutOfMemoryException($"This step needs {Units.Bytes(size)} more working memory, but only {Units.Bytes(Limit - arena.Mapped)} more of the {Units.Bytes(Limit)} it may use is left.");
            }
            arena.Map(offset, size);
            Reserved = Math.Max(Reserved, arena.Mapped);
        }
        return Hand(only, offset, size, bytes);
    }

    public DeviceBuffer Rent(long elements, DType type) => Rent(Math.Max(1, elements) * DTypes.Size(type));

    public void Return(DeviceBuffer buffer)
    {
        if (!rented.Remove(buffer.Pointer, out var piece))
        {
            throw new InvalidOperationException("That buffer isn't from this pool, or was already returned.");
        }
        InUse -= piece.Size;
        piece.Segment.Give(piece.Offset, piece.Size);
    }

    public void Dispose()
    {
        foreach (Segment segment in segments)
        {
            segment.Memory?.Dispose();
        }
        arena?.Dispose();
        segments.Clear();
        rented.Clear();
        Reserved = 0;
    }

    private DeviceBuffer Hand(Segment segment, long offset, long size, long bytes)
    {
        var buffer = new DeviceBuffer(segment.Base + (ulong)offset, bytes);
        rented[buffer.Pointer] = (segment, offset, size);
        InUse += size;
        Peak = Math.Max(Peak, InUse);
        return buffer;
    }

    /// <summary>A stretch of VRAM and the free pieces in it, in address order.</summary>
    private sealed class Segment(ulong start, long bytes, DeviceMemory? memory = null)
    {
        private readonly List<(long Offset, long Bytes)> free = bytes > 0 ? [(0, bytes)] : [];

        public ulong Base { get; } = start;

        public DeviceMemory? Memory { get; } = memory;

        public long FreeBytes(int index) => free[index].Bytes;

        /// <summary>The free piece that fits most tightly, the lowest on a tie, or -1.</summary>
        public int BestFit(long size)
        {
            int best = -1;
            for (int i = 0; i < free.Count; i++)
            {
                if (free[i].Bytes >= size && (best < 0 || free[i].Bytes < free[best].Bytes))
                {
                    best = i;
                }
            }
            return best;
        }

        public long Take(int index, long size)
        {
            (long start, long available) = free[index];
            if (available == size)
            {
                free.RemoveAt(index);
            }
            else
            {
                free[index] = (start + size, available - size);
            }
            return start;
        }

        /// <summary>The tightest free piece (the lowest on a tie) that holds <paramref name="size"/> bytes without mapping anything new, or -1.</summary>
        public int BestFitMapped(long size, VirtualArena arena)
        {
            int best = -1;
            long bestRoom = long.MaxValue;
            for (int i = 0; i < free.Count; i++)
            {
                // A piece counts by the part of it that's mapped: the open end of the range is mapped only so far.
                long room = Math.Min(free[i].Bytes, arena.MappedFrom(free[i].Offset));
                if (room >= size && room < bestRoom)
                {
                    (best, bestRoom) = (i, room);
                }
            }
            return best;
        }

        /// <summary>VRAM mapped under free space that could be given back.</summary>
        public long IdleMapped(VirtualArena arena) => free.Sum(f => arena.Releasable(f.Offset, f.Bytes));

        public void UnmapFree(VirtualArena arena)
        {
            foreach ((long offset, long bytes) in free)
            {
                arena.Unmap(offset, bytes);
            }
        }

        // Insert in order, then merge with the neighbours on either side.
        public void Give(long offset, long size)
        {
            int index = 0;
            while (index < free.Count && free[index].Offset < offset)
            {
                index++;
            }
            free.Insert(index, (offset, size));
            if (index + 1 < free.Count && free[index].Offset + free[index].Bytes == free[index + 1].Offset)
            {
                free[index] = (free[index].Offset, free[index].Bytes + free[index + 1].Bytes);
                free.RemoveAt(index + 1);
            }
            if (index > 0 && free[index - 1].Offset + free[index - 1].Bytes == free[index].Offset)
            {
                free[index - 1] = (free[index - 1].Offset, free[index - 1].Bytes + free[index].Bytes);
                free.RemoveAt(index);
            }
        }
    }
}

/// <summary>
/// A model's weights, converted to the compute type and laid out the way the kernels want them: convolution
/// weights reordered to [Cout, R, S, Cin], and projections that run together (an attention's q, k and v) side by
/// side so one multiply does all three. Weights come in groups (a block of the model, say). Normally every group is
/// in one exactly sized block of VRAM. Two things make them take less:
/// <list type="bullet">
/// <item>Streaming: some groups live in page-locked system memory instead and are copied through a small ring in
/// VRAM just ahead of their use, on a copy stream of their own, so the copies overlap the work. The results are
/// exactly the same.</item>
/// <item>Fewer bits: the big matrices are kept in 8 (or 4) bits, every 64 values sharing a scale. In 8 bits the
