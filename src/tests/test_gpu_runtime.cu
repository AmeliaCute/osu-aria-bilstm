#include <gpu/Arena.hpp>
#include <gpu/BlasLt.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace
{
    __global__ void scaleKernel(float* values, int count, float factor)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;

        if(index < count) values[index] *= factor;
    }

    int failures = 0;

    void expect(bool condition, const char* what)
    {
        if(condition) return;

        std::printf("FAILED: %s\n", what);
        ++failures;
    }

    void testArena()
    {
        osubilstm::gpu::ArenaSizer sizer;
        sizer.Take<float>(10);
        sizer.Take<double>(3);
        expect(sizer.Bytes() == 512, "arena sizer aligns every block to 256 bytes");

        osubilstm::gpu::Arena arena(sizer.Bytes());
        float* first = arena.Take<float>(10);
        double* second = arena.Take<double>(3);
        expect(reinterpret_cast<uintptr_t>(second) - reinterpret_cast<uintptr_t>(first) == 256, "arena offsets");
        expect(arena.Used() == arena.Capacity(), "arena fully used");

        bool threw = false;

        try
        {
            arena.Take<float>(1);
        }
        catch(const std::length_error&)
        {
            threw = true;
        }

        expect(threw, "arena overflow throws");
    }

    void testGraphReplay()
    {
        constexpr int COUNT = 1000;
        osubilstm::gpu::Stream stream;
        osubilstm::gpu::DeviceBuffer<float> values(COUNT);
        osubilstm::gpu::PinnedBuffer<float> host(COUNT);

        for(int i = 0; i < COUNT; ++i) host[i] = 1.0f;

        osubilstm::gpu::ThrowIfFailed(cudaMemcpyAsync(values.Data(), host.Data(), values.Bytes(), cudaMemcpyHostToDevice, stream.Get()), "copy");

        osubilstm::gpu::Graph graph;
        graph.Capture(stream.Get(), [&]
                      { scaleKernel<<<(COUNT + 255) / 256, 256, 0, stream.Get()>>>(values.Data(), COUNT, 2.0f); });

        for(int i = 0; i < 3; ++i) graph.Launch(stream.Get());

        osubilstm::gpu::ThrowIfFailed(cudaMemcpyAsync(host.Data(), values.Data(), values.Bytes(), cudaMemcpyDeviceToHost, stream.Get()), "copy");
        stream.Synchronize();
        expect(host[0] == 8.0f && host[COUNT - 1] == 8.0f, "graph replays the captured kernel");
    }

    void testMatmul()
    {
        constexpr int M = 64;
        constexpr int N = 48;
        constexpr int K = 40;
        std::vector<__half> a(M * K);
        std::vector<__half> b(K * N);
        std::vector<float> expected(M * N, 0.0f);

        for(int i = 0; i < M * K; ++i) a[i] = __float2half(static_cast<float>((i * 7) % 13 - 6) / 8.0f);
        for(int i = 0; i < K * N; ++i) b[i] = __float2half(static_cast<float>((i * 5) % 11 - 5) / 8.0f);

        for(int column = 0; column < N; ++column)
        {
            for(int row = 0; row < M; ++row)
            {
                for(int k = 0; k < K; ++k) expected[column * M + row] += __half2float(a[k * M + row]) * __half2float(b[column * K + k]);
            }
        }

        osubilstm::gpu::Stream stream;
        osubilstm::gpu::BlasLt blas(1 << 22);
        osubilstm::gpu::DeviceBuffer<__half> deviceA(a.size());
        osubilstm::gpu::DeviceBuffer<__half> deviceB(b.size());
        osubilstm::gpu::DeviceBuffer<float> deviceC(expected.size());
        osubilstm::gpu::ThrowIfFailed(cudaMemcpy(deviceA.Data(), a.data(), deviceA.Bytes(), cudaMemcpyHostToDevice), "a");
        osubilstm::gpu::ThrowIfFailed(cudaMemcpy(deviceB.Data(), b.data(), deviceB.Bytes(), cudaMemcpyHostToDevice), "b");

        osubilstm::gpu::MatmulShape shape;
        shape.M = M;
        shape.N = N;
        shape.K = K;
        shape.Lda = M;
        shape.Ldb = K;
        shape.Ldc = M;
        const osubilstm::gpu::Matmul matmul(blas, shape);
        matmul.Run(blas, stream.Get(), deviceA.Data(), deviceB.Data(), deviceC.Data(), 1.0f, 0.0f);

        std::vector<float> result(expected.size());
        osubilstm::gpu::ThrowIfFailed(cudaMemcpyAsync(result.data(), deviceC.Data(), deviceC.Bytes(), cudaMemcpyDeviceToHost, stream.Get()), "c");
        stream.Synchronize();

        float worst = 0.0f;

        for(size_t i = 0; i < result.size(); ++i) worst = std::fmax(worst, std::fabs(result[i] - expected[i]));

        expect(worst < 1e-4f, "cuBLASLt fp16 matmul with fp32 accumulation matches the host product");
    }
}

int main()
{
    testArena();
    testGraphReplay();
    testMatmul();

    if(failures == 0) std::printf("gpu runtime: all checks passed\n");

    return failures == 0 ? 0 : 1;
}
