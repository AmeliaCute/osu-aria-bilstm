#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cufft.h>

namespace osubilstm::gpu
{
    void ThrowIfFailed(cudaError_t status, const char* operation);
    void ThrowIfFailed(cublasStatus_t status, const char* operation);
    void ThrowIfFailed(cufftResult status, const char* operation);
    void ThrowIfLaunchFailed(const char* kernelName);
}
