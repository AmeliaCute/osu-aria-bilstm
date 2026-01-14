#include <gpu/BlasLt.hpp>
#include <gpu/Check.hpp>

#include <utility>

namespace osubilstm::gpu
{
    namespace
    {
        cublasLtMatrixLayout_t createLayout(cudaDataType_t type, int rows, int columns, int64_t leading, int batchCount, int64_t stride)
        {
            cublasLtMatrixLayout_t layout = nullptr;
            ThrowIfFailed(cublasLtMatrixLayoutCreate(&layout, type, rows, columns, leading), "MatrixLayoutCreate");

            if(batchCount <= 1) return layout;

            ThrowIfFailed(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)), "MatrixLayoutSetAttribute batch");
            ThrowIfFailed(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)), "MatrixLayoutSetAttribute stride");
            return layout;
        }

        void setPreference(cublasLtMatmulPreference_t preference, cublasLtMatmulPreferenceAttributes_t attribute, uint32_t value)
        {
            ThrowIfFailed(cublasLtMatmulPreferenceSetAttribute(preference, attribute, &value, sizeof(value)), "MatmulPreferenceSetAttribute");
        }
    }

    BlasLt::BlasLt(size_t workspaceBytes) : workspace(workspaceBytes)
    {
        ThrowIfFailed(cublasLtCreate(&handle), "cublasLtCreate");
    }

    BlasLt::~BlasLt()
    {
        if(handle) cublasLtDestroy(handle);
    }

    Matmul::Matmul(const BlasLt& blas, const MatmulShape& shape)
    {
        ThrowIfFailed(cublasLtMatmulDescCreate(&desc, shape.Compute, CUDA_R_32F), "MatmulDescCreate");
        ThrowIfFailed(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &shape.TransA, sizeof(shape.TransA)), "MatmulDescSetAttribute transA");
        ThrowIfFailed(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &shape.TransB, sizeof(shape.TransB)), "MatmulDescSetAttribute transB");

        const bool transA = shape.TransA != CUBLAS_OP_N;
        const bool transB = shape.TransB != CUBLAS_OP_N;
        layoutA = createLayout(shape.TypeA, transA ? shape.K : shape.M, transA ? shape.M : shape.K, shape.Lda, shape.BatchCount, shape.StrideA);
        layoutB = createLayout(shape.TypeB, transB ? shape.N : shape.K, transB ? shape.K : shape.N, shape.Ldb, shape.BatchCount, shape.StrideB);
        layoutC = createLayout(shape.TypeC, shape.M, shape.N, shape.Ldc, shape.BatchCount, shape.StrideC);

        cublasLtMatmulPreference_t preference = nullptr;
        ThrowIfFailed(cublasLtMatmulPreferenceCreate(&preference), "MatmulPreferenceCreate");
        const uint64_t workspaceBytes = blas.WorkspaceBytes();
        ThrowIfFailed(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceBytes, sizeof(workspaceBytes)), "MatmulPreferenceSetAttribute workspace");
        setPreference(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, shape.AlignmentBytes);
        setPreference(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, shape.AlignmentBytes);
        setPreference(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, shape.AlignmentBytes);
        setPreference(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, shape.AlignmentBytes);

        cublasLtMatmulHeuristicResult_t result{};
        int found = 0;
        const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(blas.Handle(), desc, layoutA, layoutB, layoutC, layoutC, preference, 1, &result, &found);
        cublasLtMatmulPreferenceDestroy(preference);
        ThrowIfFailed(status, "MatmulAlgoGetHeuristic");

        if(found == 0) ThrowIfFailed(CUBLAS_STATUS_NOT_SUPPORTED, "MatmulAlgoGetHeuristic found no algorithm");

        algo = result.algo;
    }

    Matmul::~Matmul()
    {
        release();
    }

    Matmul::Matmul(Matmul&& other) noexcept : desc(std::exchange(other.desc, nullptr)), layoutA(std::exchange(other.layoutA, nullptr)), layoutB(std::exchange(other.layoutB, nullptr)), layoutC(std::exchange(other.layoutC, nullptr)), algo(other.algo) {}

    Matmul& Matmul::operator=(Matmul&& other) noexcept
    {
        if(this == &other) return *this;

        release();
        desc = std::exchange(other.desc, nullptr);
        layoutA = std::exchange(other.layoutA, nullptr);
        layoutB = std::exchange(other.layoutB, nullptr);
        layoutC = std::exchange(other.layoutC, nullptr);
        algo = other.algo;
        return *this;
    }

    void Matmul::Run(const BlasLt& blas, cudaStream_t stream, const void* a, const void* b, void* c, float alpha, float beta) const
    {
        ThrowIfFailed(cublasLtMatmul(blas.Handle(), desc, &alpha, a, layoutA, b, layoutB, &beta, c, layoutC, c, layoutC, &algo, blas.Workspace(), blas.WorkspaceBytes(), stream), "cublasLtMatmul");
    }

    void Matmul::release() noexcept
    {
        if(layoutC) cublasLtMatrixLayoutDestroy(layoutC);
        if(layoutB) cublasLtMatrixLayoutDestroy(layoutB);
        if(layoutA) cublasLtMatrixLayoutDestroy(layoutA);
        if(desc) cublasLtMatmulDescDestroy(desc);

        layoutC = nullptr;
        layoutB = nullptr;
        layoutA = nullptr;
        desc = nullptr;
    }
}
