#include <data/BatchAssembler.hpp>
#include <gpu/Check.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace osubilstm::data
{
    namespace
    {
        size_t elementBytes(kernels::Precision precision)
        {
            return precision == kernels::Precision::Float16 ? sizeof(__half) : sizeof(float);
        }
    }

    BatchAssembler::BatchAssembler(const DeviceDataset& source, const kernels::BatchLayout& batchLayout, kernels::Precision inputPrecision, size_t maxWindows)
        : dataset(source), layout(batchLayout), precision(inputPrecision), windows(maxWindows), staging(maxWindows), states(static_cast<size_t>(batchLayout.Batch)), inputs(static_cast<size_t>(batchLayout.Batch) * batchLayout.Window * batchLayout.InputStride * elementBytes(inputPrecision)), targets(static_cast<size_t>(batchLayout.Batch) * batchLayout.Window)
    {
        kernels::InitializeShapePrototypes();
    }

    void BatchAssembler::SetWindows(std::span<const kernels::WindowRef> source, cudaStream_t stream)
    {
        if(source.size() > windows.Size()) throw std::length_error("window table capacity exceeded");

        gpu::ThrowIfFailed(cudaStreamSynchronize(stream), "wait before window upload");
        std::ranges::copy(source, staging.Data());
        windowCount = static_cast<int>(source.size());
        gpu::ThrowIfFailed(cudaMemcpyAsync(windows.Data(), staging.Data(), source.size_bytes(), cudaMemcpyHostToDevice, stream), "upload window table");
    }

    void BatchAssembler::Record(const int* deviceStep, const kernels::AugmentSettings& augment, cudaStream_t stream) const
    {
        kernels::StepSource source;
        source.Windows = windows.Data();
        source.Step = deviceStep;
        source.WindowCount = std::max(windowCount, 1);
        kernels::LaunchWindowSetup(dataset.View(), source, layout, augment, states.Data(), stream);
        kernels::LaunchGather(dataset.View(), states.Data(), layout, precision, inputs.Data(), stream);
        kernels::LaunchTargets(dataset.View(), states.Data(), layout, targets.Data(), stream);
    }
}
