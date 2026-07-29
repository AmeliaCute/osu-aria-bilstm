#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Metrics.hpp>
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

    int graphWindowErrors(const pack::PackReader& pack, const std::filesystem::path& directory, const std::vector<kernels::WindowRef>& windows)
    {
        const data::DeviceDataset dataset(pack, directory, data::Residency::Streamed, 0);
        kernels::BatchLayout layout;
        layout.Batch = BATCH;
        layout.Window = WINDOW;
        data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float16, windows.size());
        gpu::Stream stream;
        gpu::DeviceBuffer<int> step(1);
        gpu::ThrowIfFailed(cudaMemsetAsync(step.Data(), 0, sizeof(int), stream.Get()), "step");
        gpu::Graph graph;
        graph.Capture(stream.Get(), [&] {
            assembler.Record(step.Data(), kernels::AugmentSettings{}, stream.Get());
            kernels::LaunchIncrement(step.Data(), stream.Get()); });
        assembler.SetWindows(windows, stream.Get());
        int errors = 0;

        for(int s = 0; s < STEPS; ++s)
        {
            assembler.Prepare(s, stream.Get());
            graph.Launch(stream.Get());
            std::vector<kernels::WindowState> states(BATCH);
            gpu::ThrowIfFailed(cudaMemcpyAsync(states.data(), assembler.States(), states.size() * sizeof(kernels::WindowState), cudaMemcpyDeviceToHost, stream.Get()), "states");
            stream.Synchronize();

            for(int b = 0; b < BATCH; ++b) errors += states[b].Start == windows[(static_cast<size_t>(s) * BATCH + b) % windows.size()].Start ? 0 : 1;
        }

        return errors;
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

    const int graphErrors = graphWindowErrors(pack, directory, windows);
    checker.Expect(graphErrors == 0, "a graph captured before the window table is set still walks the whole table");
    std::cout << "streamed batches identical to resident: " << identical << " / " << STEPS << "\n";
    checker.Expect(identical == STEPS, "streamed windows give bit-identical inputs and targets, including partial windows at the song end");
    std::filesystem::remove_all(directory);
    return checker.Finish("window streamer");
}
