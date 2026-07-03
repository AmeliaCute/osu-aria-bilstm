#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <pack/PackReader.hpp>
#include <tests/SyntheticPack.hpp>

#include <cstring>
#include <iostream>
#include <vector>

namespace
{
    using namespace osubilstm;
    constexpr int BATCH = 8;
    constexpr int WINDOW = 384;
    constexpr int STEPS = 6;

    struct Snapshot
    {
        std::vector<unsigned char> Inputs;
        std::vector<kernels::FrameTarget> Targets;
    };

    std::vector<Snapshot> run(const pack::PackReader& pack, const std::filesystem::path& directory, data::Residency residency, const std::vector<kernels::WindowRef>& windows)
    {
        const data::DeviceDataset dataset(pack, directory, residency, 0);
        kernels::BatchLayout layout;
        layout.Batch = BATCH;
        layout.Window = WINDOW;
        layout.InputRows = config::FULL_INPUT_SIZE;
        layout.InputStride = config::AlignUp(config::FULL_INPUT_SIZE, config::INPUT_ALIGNMENT);
        data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float16, windows.size());
        gpu::Stream stream;
        assembler.SetWindows(windows, stream.Get());
        gpu::DeviceBuffer<int> step(1);
        kernels::AugmentSettings augment;
        augment.Enabled = 1;
        augment.Seed = 21;
        std::vector<Snapshot> snapshots;

        for(int s = 0; s < STEPS; ++s)
        {
            gpu::ThrowIfFailed(cudaMemcpyAsync(step.Data(), &s, sizeof(int), cudaMemcpyHostToDevice, stream.Get()), "step");
            assembler.Prepare(s, stream.Get());
            assembler.Record(step.Data(), augment, stream.Get());
            Snapshot snapshot{std::vector<unsigned char>(assembler.InputBytes()), std::vector<kernels::FrameTarget>(static_cast<size_t>(BATCH) * WINDOW)};
            gpu::ThrowIfFailed(cudaMemcpyAsync(snapshot.Inputs.data(), assembler.Inputs(), snapshot.Inputs.size(), cudaMemcpyDeviceToHost, stream.Get()), "inputs");
            gpu::ThrowIfFailed(cudaMemcpyAsync(snapshot.Targets.data(), assembler.Targets(), snapshot.Targets.size() * sizeof(kernels::FrameTarget), cudaMemcpyDeviceToHost, stream.Get()), "targets");
            stream.Synchronize();
            snapshots.push_back(std::move(snapshot));
        }

        return snapshots;
    }
}

int main()
{
    tests::Checker checker;
    const std::filesystem::path directory = tests::WriteSyntheticPack("osubilstm_window_streamer");
    const pack::PackReader pack(directory);
    std::vector<kernels::WindowRef> windows;

    for(uint32_t start = 0; start < tests::SYNTHETIC_FRAMES; start += 293) windows.push_back({0, start});

    const std::vector<Snapshot> resident = run(pack, directory, data::Residency::Device, windows);
    const std::vector<Snapshot> streamed = run(pack, directory, data::Residency::Streamed, windows);
    int identical = 0;

    for(int s = 0; s < STEPS; ++s)
    {
        const bool inputs = resident[s].Inputs == streamed[s].Inputs;
        const bool targets = std::memcmp(resident[s].Targets.data(), streamed[s].Targets.data(), resident[s].Targets.size() * sizeof(kernels::FrameTarget)) == 0;
        identical += inputs && targets ? 1 : 0;
    }

    std::cout << "streamed batches identical to resident: " << identical << " / " << STEPS << "\n";
    checker.Expect(identical == STEPS, "streamed windows give bit-identical inputs and targets, including partial windows at the song end");
    std::filesystem::remove_all(directory);
    return checker.Finish("window streamer");
}
