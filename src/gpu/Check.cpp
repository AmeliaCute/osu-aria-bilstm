#include <gpu/Check.hpp>

#include <format>
#include <stdexcept>

namespace osubilstm::gpu
{
    void ThrowIfFailed(cudaError_t status, const char* operation)
    {
        if(status == cudaSuccess) return;

        throw std::runtime_error(std::format("CUDA {} failed: {}", operation, cudaGetErrorString(status)));
    }

    void ThrowIfFailed(cublasStatus_t status, const char* operation)
    {
        if(status == CUBLAS_STATUS_SUCCESS) return;

        throw std::runtime_error(std::format("cuBLASLt {} failed: {}", operation, static_cast<int>(status)));
    }

    void ThrowIfFailed(cufftResult status, const char* operation)
    {
        if(status == CUFFT_SUCCESS) return;

        throw std::runtime_error(std::format("cuFFT {} failed: {}", operation, static_cast<int>(status)));
    }

    void ThrowIfLaunchFailed(const char* kernelName)
    {
        ThrowIfFailed(cudaGetLastError(), kernelName);
    }
}
