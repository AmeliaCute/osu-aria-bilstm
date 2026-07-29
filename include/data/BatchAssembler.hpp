#pragma once

#include <data/DeviceDataset.hpp>
#include <data/WindowStreamer.hpp>
#include <gpu/DeviceBuffer.hpp>
#include <kernels/Batch.hpp>

#include <optional>
#include <span>
#include <vector>

namespace osubilstm::data
{
    class BatchAssembler
    {
        public:
        BatchAssembler(const DeviceDataset& dataset, const kernels::BatchLayout& layout, kernels::Precision precision, size_t maxWindows);

        void SetWindows(std::span<const kernels::WindowRef> windows, cudaStream_t stream);
        void Prepare(int step, cudaStream_t stream);
        void Record(const int* deviceStep, const kernels::AugmentSettings& augment, cudaStream_t stream) const;

        int StepsPerEpoch() const { return windowCount / layout.Batch; }

        int WindowCount() const { return windowCount; }

        const kernels::BatchLayout& Layout() const { return layout; }

        kernels::Precision InputPrecision() const { return precision; }

        void* Inputs() const { return inputs.Data(); }

        const kernels::FrameTarget* Targets() const { return targets.Data(); }

        const kernels::WindowState* States() const { return states.Data(); }

        size_t InputBytes() const { return inputs.Bytes(); }

        private:
        const DeviceDataset& dataset;
        kernels::BatchLayout layout;
        kernels::Precision precision;
        int windowCount = 0;
        gpu::DeviceBuffer<kernels::WindowRef> windows;
        gpu::PinnedBuffer<kernels::WindowRef> staging;
        gpu::PinnedBuffer<int> stagedCount;
        gpu::DeviceBuffer<int> deviceCount;
        gpu::DeviceBuffer<kernels::WindowState> states;
        gpu::DeviceBuffer<unsigned char> inputs;
        gpu::DeviceBuffer<kernels::FrameTarget> targets;
        std::optional<WindowStreamer> streamer;
        std::vector<kernels::WindowRef> stepWindows;

        kernels::DatasetView view() const;
    };
}
