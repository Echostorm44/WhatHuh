using System.Text;

namespace WhatHuh.Speech;

/// <summary>One NVIDIA GPU as the driver describes it, read without creating a context (which would cost VRAM).</summary>
internal sealed record GpuInfo(int Ordinal, string Name, int Major, int Minor, long TotalBytes, int Multiprocessors)
{
    /// <summary>Ampere, the RTX 30 series: the first with bfloat16, which the language model runs in.</summary>
    private const int MinimumCapability = 86;

    /// <summary>Whether the driver can map physical VRAM into reserved address ranges, which lets working memory grow in 2 MB steps.</summary>
    public bool VirtualMemory { get; init; }

    /// <summary>The L2 cache, in bytes: how much of a multiply's inputs can be read once and used many times.</summary>
    public long L2Bytes { get; init; }

    public bool Supported => Major * 10 + Minor >= MinimumCapability;
}

/// <summary>What was found when looking for a GPU Canary can use: one of them, or in plain words what's wrong.</summary>
internal sealed record GpuReport(GpuInfo? Best, string? Problem);

/// <summary>Finds NVIDIA GPUs through the driver. Never throws.</summary>
internal static unsafe class GpuDetection
{
    private const string Needs = "Canary needs an NVIDIA RTX 30 series or newer";

    public static GpuReport Detect()
    {
        try
        {
            CuResult init = Cuda.Init(0);
            if (init == CuResult.NoDevice)
            {
                return new GpuReport(null, $"{Needs}, and no NVIDIA GPU was found.");
            }
            Cuda.Check(init, "Starting the CUDA driver");
            int count;
            Cuda.Check(Cuda.DeviceGetCount(&count), "Counting GPUs");
            GpuInfo[] devices = [.. Enumerable.Range(0, count).Select(Describe)];
            GpuInfo? best = devices.Where(d => d.Supported).MaxBy(d => d.TotalBytes);
            return best is not null ? new GpuReport(best, null)
                : new GpuReport(null, devices.Length == 0 ? $"{Needs}, and no NVIDIA GPU was found." : $"{Needs}. This computer has the {devices[0].Name}.");
        }
        catch (DllNotFoundException)
        {
            return new GpuReport(null, $"{Needs}, with its driver, and no NVIDIA driver is installed.");
        }
        catch (EntryPointNotFoundException)
        {
            return new GpuReport(null, "The NVIDIA driver is too old for Canary. Update it from nvidia.com.");
        }
        catch (CudaException e)
        {
            return new GpuReport(null, $"The NVIDIA driver reported a problem: {e.Message}");
        }
    }

    private static GpuInfo Describe(int ordinal)
    {
        int device;
        Cuda.Check(Cuda.DeviceGet(&device, ordinal), "Opening a GPU");
        byte* name = stackalloc byte[256];
        Cuda.Check(Cuda.DeviceGetName(name, 256, device), "Reading the GPU's name");
        nuint total;
        Cuda.Check(Cuda.DeviceTotalMem(&total, device), "Reading the GPU's memory size");
        return new GpuInfo(
            ordinal,
            Encoding.UTF8.GetString(name, new ReadOnlySpan<byte>(name, 256).IndexOf((byte)0)),
            Attribute(device, CuDeviceAttribute.ComputeCapabilityMajor),
            Attribute(device, CuDeviceAttribute.ComputeCapabilityMinor),
            (long)total,
            Attribute(device, CuDeviceAttribute.MultiprocessorCount))
        {
            L2Bytes = Attribute(device, CuDeviceAttribute.L2CacheSize),
            VirtualMemory = Attribute(device, CuDeviceAttribute.VirtualMemoryManagementSupported) != 0,
        };
    }

    private static int Attribute(int device, CuDeviceAttribute attribute)
    {
        int value;
        Cuda.Check(Cuda.DeviceGetAttribute(&value, attribute, device), $"Reading GPU attribute {attribute}");
        return value;
    }
}

/// <summary>
/// A hold on one GPU: its primary context, made current on whichever thread calls in. Creating a context
/// costs a few hundred MB of VRAM, so this exists only while there's GPU work to do.
/// </summary>
internal sealed unsafe class GpuContext : IDisposable
{
    private readonly nint context;
    private bool disposed;

    private GpuContext(GpuInfo device, nint context)
    {
        Device = device;
        this.context = context;
    }

    public GpuInfo Device { get; }

    /// <summary>
    /// Whether work is being captured into a graph (see <see cref="GpuGraph"/>): nothing queued runs until the graph
    /// is launched, so nothing may wait on the GPU meanwhile, nor take back memory captured work will use.
    /// </summary>
    public bool Capturing { get; internal set; }

    public static GpuContext Open(GpuInfo device)
    {
        Cuda.Check(Cuda.Init(0), "Starting the CUDA driver");
        nint handle;
        Cuda.Check(Cuda.DevicePrimaryCtxRetain(&handle, device.Ordinal), $"Opening the {device.Name}");
        var gpu = new GpuContext(device, handle);
        gpu.Bind();
        return gpu;
    }

    /// <summary>Makes this context current on the calling thread. Async code can resume on any thread, so every GPU call binds first.</summary>
    public void Bind()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        Cuda.Check(Cuda.CtxSetCurrent(context), "Selecting the GPU");
    }

    /// <summary>Free and total VRAM right now, as the driver sees it.</summary>
    public (long Free, long Total) Memory()
    {
        Bind();
        nuint free;
        nuint total;
        Cuda.Check(Cuda.MemGetInfo(&free, &total), "Reading free GPU memory");
        return ((long)free, (long)total);
    }

    public void SetLimit(int limit, long bytes)
    {
        Bind();
        Cuda.Check(Cuda.CtxSetLimit(limit, (nuint)bytes), "Setting a GPU context limit");
    }

    public DeviceMemory Allocate(long bytes) => new(this, bytes);

    public GpuStream CreateStream() => new(this);

    public void Synchronize()
    {
        Bind();
        Cuda.Check(Cuda.CtxSynchronize(), "Waiting for the GPU");
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }
        disposed = true;
        Cuda.DevicePrimaryCtxRelease(Device.Ordinal);
    }
}

/// <summary>A view of device memory. It owns nothing; whatever handed it out decides how long it lives.</summary>
internal readonly record struct DeviceBuffer(ulong Pointer, long Bytes)
{
    public static DeviceBuffer None => default;

    public bool IsNone => Pointer == 0;

    public DeviceBuffer Slice(long offset, long bytes)
    {
        if (offset < 0 || bytes < 0 || offset + bytes > Bytes)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"A slice of {bytes} bytes at {offset} doesn't fit in {Bytes} bytes.");
        }
        return new DeviceBuffer(Pointer + (ulong)offset, bytes);
    }
}

/// <summary>One device allocation, freed when disposed.</summary>
internal sealed unsafe class DeviceMemory : IDisposable
{
    private readonly GpuContext gpu;
    private ulong pointer;

    public DeviceMemory(GpuContext gpu, long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bytes);
        this.gpu = gpu;
        gpu.Bind();
        ulong allocated;
        CuResult result = Cuda.MemAlloc(&allocated, (nuint)bytes);
        if (result == CuResult.OutOfMemory)
        {
            (long free, _) = gpu.Memory();
            throw new OutOfMemoryException($"The GPU couldn't find {Units.Bytes(bytes)} of free VRAM (it has {Units.Bytes(free)} free).");
        }
        Cuda.Check(result, $"Allocating {Units.Bytes(bytes)} of VRAM");
        pointer = allocated;
        Bytes = bytes;
    }

    public long Bytes { get; }

    public DeviceBuffer Buffer => pointer != 0 ? new DeviceBuffer(pointer, Bytes) : throw new ObjectDisposedException(nameof(DeviceMemory));

    public void Dispose()
    {
        if (pointer == 0)
        {
            return;
        }
        gpu.Bind();
        Cuda.MemFree(pointer);
        pointer = 0;
    }
}

/// <summary>
/// One contiguous range of addresses whose VRAM is mapped in only as it's needed, in the driver's smallest steps
/// (2 MB). A working pool built on it never holds more than its high-water mark rounded to 2 MB, where separate
/// allocations would round each growth up to a segment and leave gaps between segments that nothing can span.
/// </summary>
internal sealed unsafe class VirtualArena : IDisposable
{
    private readonly GpuContext gpu;
    private readonly long reservedBytes;
    private readonly bool[] present;
    private readonly List<(int First, int Count, ulong Handle)> runs = [];
    private int[] counts;
    private bool countsStale = true;
    private bool disposed;

    /// <summary>
    /// Reserves address space for up to <paramref name="addressBytes"/> of pieces, with VRAM mapped only where pieces
    /// are. The range is wider than the VRAM it may hold, so a piece can always find room without anything moving.
    /// </summary>
    public VirtualArena(GpuContext gpu, long addressBytes)
    {
        this.gpu = gpu;
        Granularity = GranularityOf(gpu);
        reservedBytes = Round(Math.Max(addressBytes, Granularity));
        int granules = checked((int)(reservedBytes / Granularity));
        present = new bool[granules];
        counts = new int[granules + 1];
        gpu.Bind();
        ulong address;
        Cuda.Check(Cuda.MemAddressReserve(&address, (nuint)reservedBytes, 0, 0, 0), "Reserving GPU address space");
        Base = address;
    }

    public static bool Supported(GpuContext gpu) => gpu.Device.VirtualMemory;

    public ulong Base { get; }

    public long Granularity { get; }

    /// <summary>VRAM mapped into the range right now.</summary>
    public long Mapped { get; private set; }

    public long Capacity => reservedBytes;

    public long Round(long bytes) => (bytes + Granularity - 1) / Granularity * Granularity;

    /// <summary>How many bytes would have to be mapped for [offset, offset + bytes) to be usable.</summary>
    public long Missing(long offset, long bytes)
    {
        if (countsStale)
        {
            // Mapping changes rarely, so the running count is rebuilt only after it does.
            for (int g = 0; g < present.Length; g++)
            {
                counts[g + 1] = counts[g] + (present[g] ? 1 : 0);
            }
            countsStale = false;
        }
        (int first, int end) = Granules(offset, bytes);
        return ((end - first) - (counts[end] - counts[first])) * Granularity;
    }

    private (int First, int End) Granules(long offset, long bytes) =>
        ((int)(offset / Granularity), (int)((offset + bytes + Granularity - 1) / Granularity));

    /// <summary>How far from <paramref name="offset"/> VRAM is mapped without a break.</summary>
    public long MappedFrom(long offset)
    {
        int g = (int)(offset / Granularity);
        int end = g;
        while (end < present.Length && present[end])
        {
            end++;
        }
        return Math.Max(0, end * Granularity - offset);
    }

    /// <summary>Maps VRAM under every granule [offset, offset + bytes) touches that has none yet.</summary>
    public void Map(long offset, long bytes)
    {
        (int first, int end) = Granules(offset, bytes);
        int g = first;
        while (g < end)
        {
            if (present[g])
            {
                g++;
                continue;
            }
            // A run of granules with nothing mapped gets one allocation, mapped and opened in one go.
            int runEnd = g;
            while (runEnd < end && !present[runEnd])
            {
                runEnd++;
            }
            MapRun(g, runEnd - g);
            g = runEnd;
        }
    }

    /// <summary>
    /// Gives back every mapped run wholly inside [offset, offset + bytes) (a run is what one call to <see cref="Map"/>
    /// added). Nothing may still be using it.
    /// </summary>
    public void Unmap(long offset, long bytes)
    {
        int first = (int)((offset + Granularity - 1) / Granularity), end = (int)((offset + bytes) / Granularity);
        for (int r = runs.Count - 1; r >= 0; r--)
        {
            (int start, int count, ulong handle) = runs[r];
            if (start < first || start + count > end)
            {
                continue;
            }
            runs.RemoveAt(r);
            for (int g = start; g < start + count; g++)
            {
                present[g] = false;
            }
            countsStale = true;
            long size = count * Granularity;
            Mapped -= size;
            gpu.Bind();
            Cuda.MemUnmap(Base + (ulong)(start * Granularity), (nuint)size);
            Cuda.MemRelease(handle);
        }
    }

    /// <summary>VRAM under runs wholly inside [offset, offset + bytes): what <see cref="Unmap"/> would give back.</summary>
    public long Releasable(long offset, long bytes)
    {
        int first = (int)((offset + Granularity - 1) / Granularity), end = (int)((offset + bytes) / Granularity);
        long total = 0;
        foreach ((int start, int count, ulong _) in runs)
        {
            if (start >= first && start + count <= end)
            {
                total += count * Granularity;
            }
        }
        return total;
    }

    private void MapRun(int first, int count)
    {
        long size = count * Granularity;
        ulong at = Base + (ulong)(first * Granularity);
        ulong handle = 0;
        gpu.Bind();
        CuMemAllocationProp prop = Properties(gpu);
        CuResult created = Cuda.MemCreate(&handle, (nuint)size, &prop, 0);
        if (created == CuResult.OutOfMemory)
        {
            (long free, _) = gpu.Memory();
            throw new OutOfMemoryException($"The GPU couldn't find {Units.Bytes(size)} more VRAM for working memory (it has {Units.Bytes(free)} free).");
        }
        Cuda.Check(created, $"Allocating {Units.Bytes(size)} of VRAM");
        CuResult mapped = Cuda.MemMap(at, (nuint)size, 0, handle, 0);
        if (mapped != CuResult.Success)
        {
            Cuda.MemRelease(handle);
            Cuda.Check(mapped, "Mapping VRAM");
        }
        var access = new CuMemAccessDesc { LocationType = 1, LocationId = gpu.Device.Ordinal, Flags = 3 };
        CuResult allowed = Cuda.MemSetAccess(at, (nuint)size, &access, 1);
        if (allowed != CuResult.Success)
        {
            Cuda.MemUnmap(at, (nuint)size);
            Cuda.MemRelease(handle);
            Cuda.Check(allowed, "Opening mapped VRAM");
        }
        for (int g = first; g < first + count; g++)
        {
            present[g] = true;
        }
        runs.Add((first, count, handle));
        countsStale = true;
        Mapped += size;
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }
        disposed = true;
        // Work queued on any stream may still be reading or writing here: unmapping under it is an illegal address.
        // (After a fault the wait reports it again; the memory goes back all the same.)
        if (Mapped > 0)
        {
            gpu.Bind();
            Cuda.CtxSynchronize();
        }
        Unmap(0, reservedBytes);
        gpu.Bind();
        Cuda.MemAddressFree(Base, (nuint)reservedBytes);
    }

    private static CuMemAllocationProp Properties(GpuContext gpu) =>
        new() { Type = 1, LocationType = 1, LocationId = gpu.Device.Ordinal };

    private static long GranularityOf(GpuContext gpu)
    {
        gpu.Bind();
        CuMemAllocationProp prop = Properties(gpu);
        nuint granularity;
        Cuda.Check(Cuda.MemGetAllocationGranularity(&granularity, &prop, 0), "Reading the VRAM mapping granularity");
        return (long)granularity;
    }
}

/// <summary>Page-locked host memory, which the GPU can copy from directly and asynchronously. Allocated directly, never pooled.</summary>
internal sealed unsafe class PinnedBuffer : IDisposable
{
    private readonly GpuContext gpu;
    private void* pointer;

    public PinnedBuffer(GpuContext gpu, int bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bytes);
        this.gpu = gpu;
        Length = bytes;
        gpu.Bind();
        void* allocated;
        Cuda.Check(Cuda.MemHostAlloc(&allocated, (nuint)bytes, Cuda.HostAllocPortable), $"Allocating {Units.Bytes(bytes)} of pinned memory");
        pointer = allocated;
    }

    public int Length { get; }

    public void* Pointer => pointer != null ? pointer : throw new ObjectDisposedException(nameof(PinnedBuffer));

    public Span<byte> Span => new(Pointer, Length);

    public void Dispose()
    {
        if (pointer == null)
        {
            return;
        }
        gpu.Bind();
        Cuda.MemFreeHost(pointer);
        pointer = null;
    }
}

/// <summary>An ordered queue of GPU work. Work on different streams can overlap, which is how copies hide behind compute.</summary>
internal sealed unsafe class GpuStream : IDisposable
{
    private readonly GpuContext gpu;
    private nint stream;

    public GpuStream(GpuContext gpu)
    {
        this.gpu = gpu;
        gpu.Bind();
        nint created;
        Cuda.Check(Cuda.StreamCreate(&created, Cuda.StreamNonBlocking), "Creating a GPU stream");
        stream = created;
    }

    public nint Handle => stream != 0 ? stream : throw new ObjectDisposedException(nameof(GpuStream));

    public void Synchronize()
    {
        gpu.Bind();
        Cuda.Check(Cuda.StreamSynchronize(Handle), "Waiting for the GPU");
    }

    /// <summary>Copies host data to the device and waits for it.</summary>
    public void Upload<T>(ReadOnlySpan<T> source, DeviceBuffer destination)
        where T : unmanaged
    {
        long bytes = (long)source.Length * sizeof(T);
        if (bytes > destination.Bytes)
        {
            throw new ArgumentException($"{bytes} bytes don't fit in a {destination.Bytes}-byte buffer.", nameof(destination));
        }
        gpu.Bind();
        fixed (T* data = source)
        {
            Cuda.Check(Cuda.MemcpyHtoDAsync(destination.Pointer, data, (nuint)bytes, Handle), "Copying to the GPU");
            Synchronize(); // inside the fixed block: the array must not move until the copy is done
        }
    }

    /// <summary>Waits for queued work, then copies device data back to the host.</summary>
    public void Download<T>(DeviceBuffer source, Span<T> destination)
        where T : unmanaged
    {
        long bytes = (long)destination.Length * sizeof(T);
        if (bytes > source.Bytes)
        {
            throw new ArgumentException($"{bytes} bytes can't come from a {source.Bytes}-byte buffer.", nameof(source));
        }
        gpu.Bind();
        fixed (T* data = destination)
        {
            Cuda.Check(Cuda.MemcpyDtoHAsync(data, source.Pointer, (nuint)bytes, Handle), "Copying from the GPU");
            Synchronize();
        }
    }

    public void Dispose()
    {
        if (stream == 0)
        {
            return;
        }
        Synchronize();
        gpu.Bind();
        Cuda.StreamDestroy(stream);
        stream = 0;
    }
}

/// <summary>
/// Work captured from a stream once, launched whole as often as wanted: the GPU starts each kernel straight after the
/// last rather than waiting on the driver to hand it over.
/// </summary>
internal sealed unsafe class GpuGraph : IDisposable
{
    private nint graph;
    private nint exec;

    private GpuGraph(nint graph, nint exec)
    {
        this.graph = graph;
        this.exec = exec;
    }

    /// <summary>
    /// Captures what <paramref name="work"/> queues on the stream (it runs nothing while captured). Relaxed, so a
    /// pool may still map more memory while it captures.
    /// </summary>
    public static GpuGraph Capture(GpuContext gpu, GpuStream stream, Action work)
    {
        Cuda.Check(Cuda.StreamBeginCapture(stream.Handle, Cuda.CaptureModeRelaxed), "Starting a capture");
        nint graph = 0;
        gpu.Capturing = true;
        try
        {
            work();
        }
        finally
        {
            gpu.Capturing = false;
            Cuda.Check(Cuda.StreamEndCapture(stream.Handle, &graph), "Ending a capture");
        }
        nint exec = 0;
        Cuda.Check(Cuda.GraphInstantiate(&exec, graph, 0), "Preparing a captured graph");
        return new GpuGraph(graph, exec);
    }

    /// <summary>
    /// Captures <paramref name="work"/> again and puts it in place of what this graph holds: when it's the same work
    /// with new arguments (the next token's pass through a language model), the graph ready to launch is updated in
    /// place, far quicker than preparing a new one; otherwise a new one is prepared. Launches already queued run as
    /// they were captured.
    /// </summary>
    public void Recapture(GpuContext gpu, GpuStream stream, Action work)
    {
        Cuda.Check(Cuda.StreamBeginCapture(stream.Handle, Cuda.CaptureModeRelaxed), "Starting a capture");
        nint captured = 0;
        gpu.Capturing = true;
        try
        {
            work();
        }
        finally
        {
            gpu.Capturing = false;
            Cuda.Check(Cuda.StreamEndCapture(stream.Handle, &captured), "Ending a capture");
        }
        byte* info = stackalloc byte[24];
        if (Cuda.GraphExecUpdate(exec, captured, info) != CuResult.Success)
        {
            Cuda.GraphExecDestroy(exec);
            nint fresh = 0;
            Cuda.Check(Cuda.GraphInstantiate(&fresh, captured, 0), "Preparing a captured graph");
            exec = fresh;
        }
        Cuda.GraphDestroy(graph);
        graph = captured;
    }

    public void Launch(GpuStream stream) => Cuda.Check(Cuda.GraphLaunch(exec, stream.Handle), "Launching a graph");

    public void Dispose()
    {
        if (exec != 0)
        {
            Cuda.GraphExecDestroy(exec);
            exec = 0;
        }
        if (graph != 0)
        {
            Cuda.GraphDestroy(graph);
            graph = 0;
        }
    }
}

/// <summary>A marker in a stream: wait on it to know everything queued before it has finished.</summary>
internal sealed unsafe class GpuEvent : IDisposable
{
    private readonly GpuContext gpu;
    private nint handle;

    public GpuEvent(GpuContext gpu)
    {
        this.gpu = gpu;
        gpu.Bind();
        nint created;
        Cuda.Check(Cuda.EventCreate(&created, Cuda.EventDisableTiming), "Creating a GPU event");
        handle = created;
    }

    public void Record(GpuStream stream)
    {
        gpu.Bind();
        Cuda.Check(Cuda.EventRecord(handle, stream.Handle), "Recording a GPU event");
    }

    public void Wait()
    {
        gpu.Bind();
        Cuda.Check(Cuda.EventSynchronize(handle), "Waiting for a GPU event");
    }

    public void Dispose()
    {
        if (handle == 0)
        {
            return;
        }
        gpu.Bind();
        Cuda.EventDestroy(handle);
        handle = 0;
    }
}

/// <summary>Human-readable sizes, in the units people see in Task Manager.</summary>
internal static class Units
{
    public static string Bytes(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):0.0} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):0.0} MB",
        >= 1L << 10 => $"{bytes / (double)(1L << 10):0.0} KB",
        _ => $"{bytes} bytes",
    };
}
