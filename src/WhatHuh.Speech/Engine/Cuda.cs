using System.Runtime.InteropServices;

namespace WhatHuh.Speech;

/// <summary>CUDA driver API results. Only the ones reacted to by name are listed; others print their driver name.</summary>
internal enum CuResult
{
    Success = 0,
    InvalidValue = 1,
    OutOfMemory = 2,
    NotInitialized = 3,
    NoDevice = 100,
    InvalidDevice = 101,
    InvalidImage = 200,
    NoBinaryForGpu = 209,
    NotFound = 500,
    NotReady = 600,
    LaunchOutOfResources = 701,
}

/// <summary>Device attributes, numbered as in cuda.h's CUdevice_attribute.</summary>
internal enum CuDeviceAttribute
{
    MaxThreadsPerBlock = 1,
    MaxSharedMemoryPerBlock = 8,
    MultiprocessorCount = 16,
    L2CacheSize = 38,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    MaxSharedMemoryPerBlockOptin = 97,
    VirtualMemoryManagementSupported = 102,
}

/// <summary>CUmemAllocationProp: physical VRAM on one device, for the virtual memory calls.</summary>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
internal struct CuMemAllocationProp
{
    public int Type;              // 1: pinned device memory
    public int RequestedHandleTypes;
    public int LocationType;      // 1: a device
    public int LocationId;        // its ordinal
    public nint Win32HandleMetaData;
    public ulong AllocFlags;
}

/// <summary>CUmemAccessDesc: who may touch a mapped range, and how.</summary>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
internal struct CuMemAccessDesc
{
    public int LocationType;
    public int LocationId;
    public int Flags;             // 3: read and write
}

/// <summary>A CUDA driver call that failed, with the driver's own name for the error.</summary>
internal sealed class CudaException(string operation, CuResult result)
    : Exception($"{operation} failed: {Cuda.ErrorName(result)} ({Cuda.ErrorText(result)})")
{
}

/// <summary>
/// The CUDA driver API, straight from nvcuda.dll, which every NVIDIA driver installs. Canary uses nothing else from
/// NVIDIA at runtime: no runtime library, no cuBLAS, no cuDNN, so there's nothing NVIDIA-shaped to ship or to break.
/// </summary>
internal static unsafe partial class Cuda
{
    private const string Library = "nvcuda";

    public const uint HostAllocPortable = 0x01;
    public const uint StreamNonBlocking = 0x01;
    public const uint EventDisableTiming = 0x02;

    public static void Check(CuResult result, string operation)
    {
        if (result != CuResult.Success)
        {
            throw new CudaException(operation, result);
        }
    }

    public static string ErrorName(CuResult result)
    {
        byte* text = null;
        try
        {
            return GetErrorName(result, &text) == CuResult.Success && text != null ? new string((sbyte*)text) : $"CUDA error {(int)result}";
        }
        catch (DllNotFoundException)
        {
            return $"CUDA error {(int)result}";
        }
    }

    public static string ErrorText(CuResult result)
    {
        byte* text = null;
        try
        {
            return GetErrorString(result, &text) == CuResult.Success && text != null ? new string((sbyte*)text) : "no description";
        }
        catch (DllNotFoundException)
        {
            return "no description";
        }
    }

    [LibraryImport(Library, EntryPoint = "cuInit")]
    public static partial CuResult Init(uint flags);

    [LibraryImport(Library, EntryPoint = "cuDriverGetVersion")]
    public static partial CuResult DriverGetVersion(int* version);

    [LibraryImport(Library, EntryPoint = "cuGetErrorName")]
    private static partial CuResult GetErrorName(CuResult error, byte** text);

    [LibraryImport(Library, EntryPoint = "cuGetErrorString")]
    private static partial CuResult GetErrorString(CuResult error, byte** text);

    [LibraryImport(Library, EntryPoint = "cuDeviceGetCount")]
    public static partial CuResult DeviceGetCount(int* count);

    [LibraryImport(Library, EntryPoint = "cuDeviceGet")]
    public static partial CuResult DeviceGet(int* device, int ordinal);

    [LibraryImport(Library, EntryPoint = "cuDeviceGetName")]
    public static partial CuResult DeviceGetName(byte* name, int length, int device);

    [LibraryImport(Library, EntryPoint = "cuDeviceGetPCIBusId")]
    public static partial CuResult DeviceGetPciBusId(byte* busId, int length, int device);

    [LibraryImport(Library, EntryPoint = "cuDeviceGetAttribute")]
    public static partial CuResult DeviceGetAttribute(int* value, CuDeviceAttribute attribute, int device);

    [LibraryImport(Library, EntryPoint = "cuDeviceTotalMem_v2")]
    public static partial CuResult DeviceTotalMem(nuint* bytes, int device);

    [LibraryImport(Library, EntryPoint = "cuDevicePrimaryCtxRetain")]
    public static partial CuResult DevicePrimaryCtxRetain(nint* context, int device);

    [LibraryImport(Library, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    public static partial CuResult DevicePrimaryCtxRelease(int device);

    [LibraryImport(Library, EntryPoint = "cuCtxSetCurrent")]
    public static partial CuResult CtxSetCurrent(nint context);

    [LibraryImport(Library, EntryPoint = "cuCtxSetLimit")]
    public static partial CuResult CtxSetLimit(int limit, nuint value);

    [LibraryImport(Library, EntryPoint = "cuFuncGetAttribute")]
    public static partial CuResult FuncGetAttribute(int* value, int attribute, nint function);

    [LibraryImport(Library, EntryPoint = "cuCtxSynchronize")]
    public static partial CuResult CtxSynchronize();

    [LibraryImport(Library, EntryPoint = "cuMemGetInfo_v2")]
    public static partial CuResult MemGetInfo(nuint* free, nuint* total);

    [LibraryImport(Library, EntryPoint = "cuMemAlloc_v2")]
    public static partial CuResult MemAlloc(ulong* pointer, nuint bytes);

    [LibraryImport(Library, EntryPoint = "cuMemFree_v2")]
    public static partial CuResult MemFree(ulong pointer);

    [LibraryImport(Library, EntryPoint = "cuMemHostAlloc")]
    public static partial CuResult MemHostAlloc(void** pointer, nuint bytes, uint flags);

    [LibraryImport(Library, EntryPoint = "cuMemFreeHost")]
    public static partial CuResult MemFreeHost(void* pointer);

    [LibraryImport(Library, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    public static partial CuResult MemcpyHtoDAsync(ulong destination, void* source, nuint bytes, nint stream);

    [LibraryImport(Library, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    public static partial CuResult MemcpyDtoHAsync(void* destination, ulong source, nuint bytes, nint stream);

    [LibraryImport(Library, EntryPoint = "cuStreamCreate")]
    public static partial CuResult StreamCreate(nint* stream, uint flags);

    [LibraryImport(Library, EntryPoint = "cuStreamDestroy_v2")]
    public static partial CuResult StreamDestroy(nint stream);

    [LibraryImport(Library, EntryPoint = "cuStreamSynchronize")]
    public static partial CuResult StreamSynchronize(nint stream);

    [LibraryImport(Library, EntryPoint = "cuEventCreate")]
    public static partial CuResult EventCreate(nint* cudaEvent, uint flags);

    [LibraryImport(Library, EntryPoint = "cuEventRecord")]
    public static partial CuResult EventRecord(nint cudaEvent, nint stream);

    [LibraryImport(Library, EntryPoint = "cuEventSynchronize")]
    public static partial CuResult EventSynchronize(nint cudaEvent);

    [LibraryImport(Library, EntryPoint = "cuEventDestroy_v2")]
    public static partial CuResult EventDestroy(nint cudaEvent);

    [LibraryImport(Library, EntryPoint = "cuModuleLoadData")]
    public static partial CuResult ModuleLoadData(nint* module, void* image);

    [LibraryImport(Library, EntryPoint = "cuModuleUnload")]
    public static partial CuResult ModuleUnload(nint module);

    [LibraryImport(Library, EntryPoint = "cuModuleGetFunction")]
    public static partial CuResult ModuleGetFunction(nint* function, nint module, byte* name);

    [LibraryImport(Library, EntryPoint = "cuFuncSetAttribute")]
    public static partial CuResult FuncSetAttribute(nint function, int attribute, int value);

    [LibraryImport(Library, EntryPoint = "cuMemAddressReserve")]
    public static partial CuResult MemAddressReserve(ulong* pointer, nuint size, nuint alignment, ulong address, ulong flags);

    [LibraryImport(Library, EntryPoint = "cuMemAddressFree")]
    public static partial CuResult MemAddressFree(ulong pointer, nuint size);

    [LibraryImport(Library, EntryPoint = "cuMemCreate")]
    public static partial CuResult MemCreate(ulong* handle, nuint size, CuMemAllocationProp* prop, ulong flags);

    [LibraryImport(Library, EntryPoint = "cuMemRelease")]
    public static partial CuResult MemRelease(ulong handle);

    [LibraryImport(Library, EntryPoint = "cuMemMap")]
    public static partial CuResult MemMap(ulong pointer, nuint size, nuint offset, ulong handle, ulong flags);

    [LibraryImport(Library, EntryPoint = "cuMemUnmap")]
    public static partial CuResult MemUnmap(ulong pointer, nuint size);

    [LibraryImport(Library, EntryPoint = "cuMemSetAccess")]
    public static partial CuResult MemSetAccess(ulong pointer, nuint size, CuMemAccessDesc* desc, nuint count);

    [LibraryImport(Library, EntryPoint = "cuMemGetAllocationGranularity")]
    public static partial CuResult MemGetAllocationGranularity(nuint* granularity, CuMemAllocationProp* prop, int option);

    [LibraryImport(Library, EntryPoint = "cuLaunchKernel")]
    public static partial CuResult LaunchKernel(
        nint function,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedBytes, nint stream, void** parameters, void** extra);

    // Graphs: work captured from a stream once and launched whole.
    public const int CaptureModeRelaxed = 2;

    [LibraryImport(Library, EntryPoint = "cuStreamBeginCapture_v2")]
    public static partial CuResult StreamBeginCapture(nint stream, int mode);

    [LibraryImport(Library, EntryPoint = "cuStreamEndCapture")]
    public static partial CuResult StreamEndCapture(nint stream, nint* graph);

    [LibraryImport(Library, EntryPoint = "cuGraphInstantiateWithFlags")]
    public static partial CuResult GraphInstantiate(nint* exec, nint graph, ulong flags);

    [LibraryImport(Library, EntryPoint = "cuGraphLaunch")]
    public static partial CuResult GraphLaunch(nint exec, nint stream);

    [LibraryImport(Library, EntryPoint = "cuGraphExecDestroy")]
    public static partial CuResult GraphExecDestroy(nint exec);

    [LibraryImport(Library, EntryPoint = "cuGraphDestroy")]
    public static partial CuResult GraphDestroy(nint graph);

    // Puts a newly captured graph's parameters into an executable one of the same shape; resultInfo is
    // CUgraphExecUpdateResultInfo (a result code, then the two nodes it names), 24 bytes.
    [LibraryImport(Library, EntryPoint = "cuGraphExecUpdate_v2")]
    public static partial CuResult GraphExecUpdate(nint exec, nint graph, void* resultInfo);
}
