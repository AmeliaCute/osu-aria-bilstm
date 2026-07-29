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
        : dataset(source), layout(batchLayout), precision(inputPrecision), windows(maxWindows), staging(maxWindows), stagedCount(1), deviceCount(1), states(static_cast<size_t>(batchLayout.Batch)), inputs(static_cast<size_t>(batchLayout.Batch) * batchLayout.Window * batchLayout.InputStride * elementBytes(inputPrecision)), targets(static_cast<size_t>(batchLayout.Batch) * batchLayout.Window)
    {
        kernels::InitializeShapePrototypes();
        gpu::ThrowIfFailed(cudaMemset(deviceCount.Data(), 0, sizeof(int)), "clear window count");

        if(!dataset.Streamed()) return;

        streamer.emplace(dataset.Pack(), dataset.PackPath(), layout);
        stepWindows.resize(static_cast<size_t>(layout.Batch));
    }

    kernels::DatasetView BatchAssembler::view() const
    {
        kernels::DatasetView result = dataset.View();

        if(!streamer) return result;

        result.Mfcc = streamer->Mfcc();
        result.Music = streamer->Music();
        result.StreamedWindow = layout.Window;
        return result;
    }

    void BatchAssembler::Prepare(int step, cudaStream_t stream)
    {
        if(!streamer || windowCount == 0) return;

        for(int b = 0; b < layout.Batch; ++b) stepWindows[b] = staging[(static_cast<size_t>(step) * layout.Batch + b) % windowCount];

        streamer->Stage(stepWindows, stream);
    }

    void BatchAssembler::SetWindows(std::span<const kernels::WindowRef> source, cudaStream_t stream)
    {
        if(source.size() > windows.Size()) throw std::length_error("window table capacity exceeded");

        gpu::ThrowIfFailed(cudaStreamSynchronize(stream), "wait before window upload");
        std::ranges::copy(source, staging.Data());
        windowCount = static_cast<int>(source.size());
        stagedCount[0] = windowCount;
        gpu::ThrowIfFailed(cudaMemcpyAsync(windows.Data(), staging.Data(), source.size_bytes(), cudaMemcpyHostToDevice, stream), "upload window table");
        gpu::ThrowIfFailed(cudaMemcpyAsync(deviceCount.Data(), stagedCount.Data(), sizeof(int), cudaMemcpyHostToDevice, stream), "upload window count");
    }

    void BatchAssembler::Record(const int* deviceStep, const kernels::AugmentSettings& augment, cudaStream_t stream) const
    {
        kernels::StepSource source;
        source.Windows = windows.Data();
        source.Step = deviceStep;
        source.WindowCount = deviceCount.Data();
        const kernels::DatasetView data = view();
        kernels::LaunchWindowSetup(data, source, layout, augment, states.Data(), stream);
        kernels::LaunchGather(data, states.Data(), layout, precision, inputs.Data(), stream);
        kernels::LaunchTargets(data, states.Data(), layout, targets.Data(), stream);
    }
}
