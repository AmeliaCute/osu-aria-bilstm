#include <gpu/Check.hpp>
#include <gpu/DeviceBuffer.hpp>

#include <cuda_runtime.h>

namespace osubilstm::gpu
{
    void* AllocateDevice(size_t bytes)
    {
        if(bytes == 0) return nullptr;

        void* pointer = nullptr;
        ThrowIfFailed(cudaMalloc(&pointer, bytes), "cudaMalloc");
        return pointer;
    }

    void FreeDevice(void* pointer) noexcept
    {
        if(pointer) cudaFree(pointer);
    }

    void* AllocatePinned(size_t bytes, bool mapped)
    {
        if(bytes == 0) return nullptr;

        void* pointer = nullptr;
        ThrowIfFailed(cudaHostAlloc(&pointer, bytes, mapped ? cudaHostAllocMapped : cudaHostAllocDefault), "cudaHostAlloc");
        return pointer;
    }

    void FreePinned(void* pointer) noexcept
    {
        if(pointer) cudaFreeHost(pointer);
    }

    void* MappedDevicePointer(void* hostPointer)
    {
        void* devicePointer = nullptr;
        ThrowIfFailed(cudaHostGetDevicePointer(&devicePointer, hostPointer, 0), "cudaHostGetDevicePointer");
        return devicePointer;
    }
}
