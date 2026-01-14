#pragma once

#include <gpu/DeviceBuffer.hpp>

#include <cublasLt.h>

#include <cstdint>

namespace osubilstm::gpu
{
    struct MatmulShape
    {
        cublasOperation_t TransA = CUBLAS_OP_N;
        cublasOperation_t TransB = CUBLAS_OP_N;
        int M = 0;
        int N = 0;
        int K = 0;
        int64_t Lda = 0;
        int64_t Ldb = 0;
        int64_t Ldc = 0;
        int BatchCount = 1;
        int64_t StrideA = 0;
        int64_t StrideB = 0;
        int64_t StrideC = 0;
        cudaDataType_t TypeA = CUDA_R_16F;
        cudaDataType_t TypeB = CUDA_R_16F;
        cudaDataType_t TypeC = CUDA_R_32F;
        cublasComputeType_t Compute = CUBLAS_COMPUTE_32F;
        uint32_t AlignmentBytes = 16;
    };

    class BlasLt
    {
        public:
        explicit BlasLt(size_t workspaceBytes);
        ~BlasLt();
        BlasLt(const BlasLt&) = delete;
        BlasLt& operator=(const BlasLt&) = delete;

        cublasLtHandle_t Handle() const { return handle; }

        void* Workspace() const { return workspace.Data(); }

        size_t WorkspaceBytes() const { return workspace.Bytes(); }

        private:
        cublasLtHandle_t handle = nullptr;
        DeviceBuffer<unsigned char> workspace;
    };

    class Matmul
    {
        public:
        Matmul() = default;
        Matmul(const BlasLt& blas, const MatmulShape& shape);
        ~Matmul();
        Matmul(const Matmul&) = delete;
        Matmul& operator=(const Matmul&) = delete;
        Matmul(Matmul&& other) noexcept;
        Matmul& operator=(Matmul&& other) noexcept;

        void Run(const BlasLt& blas, cudaStream_t stream, const void* a, const void* b, void* c, float alpha, float beta) const;

        bool Ready() const { return desc != nullptr; }

        private:
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutC = nullptr;
        cublasLtMatmulAlgo_t algo{};

        void release() noexcept;
    };
}
