#include <core/Hash.hpp>
#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <data/WindowSampler.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <kernels/HostMath.hpp>
#include <pack/PackReader.hpp>
#include <tests/PackFixture.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>

namespace
{
    using namespace osubilstm;
    constexpr int BATCH = 64;
    constexpr int WINDOW = config::WINDOW_SIZE;

    struct HostBatch
    {
        std::vector<float> Inputs;
        std::vector<kernels::WindowState> States;
    };

    HostBatch runBatch(data::BatchAssembler& assembler, int hostStep, const int* step, const kernels::AugmentSettings& augment, gpu::Stream& stream)
    {
        assembler.Prepare(hostStep, stream.Get());
        assembler.Record(step, augment, stream.Get());
        HostBatch batch;
        const kernels::BatchLayout& layout = assembler.Layout();
        batch.Inputs.resize(static_cast<size_t>(layout.Batch) * layout.Window * layout.InputStride);
        batch.States.resize(static_cast<size_t>(layout.Batch));
        gpu::ThrowIfFailed(cudaMemcpyAsync(batch.Inputs.data(), assembler.Inputs(), batch.Inputs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.Get()), "download inputs");
        gpu::ThrowIfFailed(cudaMemcpyAsync(batch.States.data(), assembler.States(), batch.States.size() * sizeof(kernels::WindowState), cudaMemcpyDeviceToHost, stream.Get()), "download states");
        stream.Synchronize();
        return batch;
    }

    const float* column(const HostBatch& batch, const kernels::BatchLayout& layout, int window, int frame)
    {
        return batch.Inputs.data() + (static_cast<size_t>(frame) * layout.Batch + window) * layout.InputStride;
    }

    double expectedRowsError(const pack::PackReader& pack, const HostBatch& batch, const kernels::BatchLayout& layout)
    {
        double worst = 0.0;

        for(int b = 0; b < layout.Batch; ++b)
        {
            const kernels::WindowState& state = batch.States[b];
            const pack::DiffRecord& diff = pack.Diffs()[state.Diff];
            const auto codes = pack.SetMfcc(pack.Sets()[diff.Set]);
            const auto timing = pack.Timing().subspan(diff.FirstTiming, diff.TimingCount);

            for(int t = 0; t < layout.Window; ++t)
            {
                const float* values = column(batch, layout, b, t);
                float expected[88] = {};
                const int frame = static_cast<int>(state.Start) + t;

                if(t < state.Actual)
                {
                    for(int k = 0; k < config::N_MFCC; ++k) expected[k] = pack::Dequantize(codes[static_cast<size_t>(frame) * config::N_MFCC + k]);

                    kernels::ConditioningRowsHost(timing.data(), static_cast<int>(timing.size()), diff, frame, expected + config::COND_ROW);
                    expected[config::DENSITY_ROW] = static_cast<float>(std::clamp(diff.Density / config::DENSITY_MAX, 0.0, 1.0));
                    expected[config::PROGRESS_ROW] = static_cast<float>(frame) / static_cast<float>(state.SongFrames);

                    for(int k = 0; k < config::N_STYLE; ++k) expected[config::STYLE_ROW + k] = diff.Style[k];
                }

                for(int row = 0; row < layout.InputStride; ++row) worst = std::max(worst, static_cast<double>(std::abs(values[row] - expected[row])));
            }
        }

        return worst;
    }

    void osuLstmJitter(const kernels::WindowState& state, std::vector<std::array<float, config::N_COND>>& rows)
    {
        const int actual = state.Actual;
        const double twoPi = 2.0 * std::numbers::pi;

        for(int pair = 0; pair < 2; ++pair)
        {
            const int sine = 8 + 2 * pair;
            std::vector<double> phase(static_cast<size_t>(actual));

            for(int u = 0; u < actual; ++u)
            {
                double p = std::atan2(static_cast<double>(rows[u][sine]), static_cast<double>(rows[u][sine + 1])) / twoPi;

                if(u > 0)
                {
                    double delta = p - phase[u - 1];
                    delta -= std::round(delta);
                    p = phase[u - 1] + delta;
                }

                phase[u] = p;
            }

            const double slope = (phase[actual - 1] - phase[0]) / (actual - 1);

            for(int u = 0; u < actual; ++u)
            {
                const double p = phase[0] + (phase[u] - phase[0]) * state.TempoScale + state.PhaseShift * slope;
                rows[u][sine] = static_cast<float>(std::sin(twoPi * p));
                rows[u][sine + 1] = static_cast<float>(std::cos(twoPi * p));
            }
        }

        for(int u = 0; u < actual; ++u) rows[u][6] = static_cast<float>(std::clamp(rows[u][6] * static_cast<double>(state.TempoScale), 0.0, 1.0));
    }

    double jitterError(const pack::PackReader& pack, const HostBatch& batch, const kernels::BatchLayout& layout)
    {
        double worst = 0.0;

        for(int b = 0; b < layout.Batch; ++b)
        {
            const kernels::WindowState& state = batch.States[b];

            if(!(state.Flags & kernels::WINDOW_JITTER)) continue;

            const pack::DiffRecord& diff = pack.Diffs()[state.Diff];
            const auto timing = pack.Timing().subspan(diff.FirstTiming, diff.TimingCount);
            std::vector<std::array<float, config::N_COND>> rows(static_cast<size_t>(state.Actual));

            for(int u = 0; u < state.Actual; ++u) kernels::ConditioningRowsHost(timing.data(), static_cast<int>(timing.size()), diff, static_cast<int>(state.Start) + u, rows[u].data());

            osuLstmJitter(state, rows);

            for(int u = 0; u < state.Actual; ++u)
            {
                for(int k = 6; k < config::N_COND; ++k) worst = std::max(worst, static_cast<double>(std::abs(column(batch, layout, b, u)[config::COND_ROW + k] - rows[u][k])));
            }
        }

        return worst;
    }

    void checkSampler(const pack::PackReader& pack, tests::Checker& checker)
    {
        data::SamplerOptions trainOptions;
        data::SamplerOptions validationOptions;
        validationOptions.Part = data::Split::Validation;
        validationOptions.Shuffle = false;
        data::WindowSampler train(pack, trainOptions);
        data::WindowSampler validation(pack, validationOptions);
        checker.Expect(train.Diffs().size() + validation.Diffs().size() == pack.Diffs().size(), "train and validation partition the diffs");

        for(uint32_t d : validation.Diffs())
        {
            const std::string_view name = pack.String(pack.Sets()[pack.Diffs()[d].Set].Name);
            checker.Expect(IsValidationSet(name.data(), name.size()), "validation split is the osu-lstm FNV-1a split");
        }

        const auto first = validation.NextEpoch();
        const auto second = validation.NextEpoch();
        checker.Expect(first.size() == second.size() && std::equal(first.begin(), first.end(), second.begin(), [](auto a, auto b) { return a.Diff == b.Diff && a.Start == b.Start; }),
                       "validation windows are identical every epoch");
        checker.Expect(train.PositiveWeight() > 1.0 && train.PositiveWeight() <= config::POS_WEIGHT_MAX, "positive weight in range");
    }

    double shuffledStagingMilliseconds(const pack::PackReader& pack, const data::DeviceDataset& dataset)
    {
        constexpr int STAGED_STEPS = 50;
        data::WindowSampler sampler(pack, data::SamplerOptions{});
        const std::vector<kernels::WindowRef> windows = sampler.NextEpoch();
        kernels::BatchLayout layout;
        layout.Batch = BATCH;
        layout.Window = WINDOW;
        data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float16, windows.size());
        gpu::Stream stream;
        assembler.SetWindows(windows, stream.Get());
        stream.Synchronize();
        const auto start = std::chrono::steady_clock::now();

        for(int step = 0; step < STAGED_STEPS; ++step) assembler.Prepare(step, stream.Get());

        stream.Synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / STAGED_STEPS;
    }
}

int main()
{
    const std::optional<std::filesystem::path> fixture = tests::PackForTests();

    if(!fixture)
    {
        std::cout << "batch inputs: no pack available, skipped\n";
        return tests::SKIPPED;
    }

    tests::Checker checker;
    const std::filesystem::path directory = *fixture;
    const auto start = std::chrono::steady_clock::now();
    const pack::PackReader pack(directory);
    const data::DeviceDataset dataset(pack, directory, data::Residency::Automatic, 1u << 30);
    checkSampler(pack, checker);
    const double stagingMilliseconds = shuffledStagingMilliseconds(pack, dataset);

    data::SamplerOptions options;
    options.Part = data::Split::All;
    options.Shuffle = false;
    data::WindowSampler sampler(pack, options);
    const std::vector<kernels::WindowRef> windows = sampler.NextEpoch();
    kernels::BatchLayout layout;
    layout.Batch = BATCH;
    layout.Window = WINDOW;
    data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float32, windows.size());
    data::BatchAssembler halfAssembler(dataset, layout, kernels::Precision::Float16, windows.size());
    gpu::Stream stream;
    assembler.SetWindows(windows, stream.Get());
    halfAssembler.SetWindows(windows, stream.Get());
    gpu::DeviceBuffer<int> step(1);
    const int stepValue = 3;
    gpu::ThrowIfFailed(cudaMemcpyAsync(step.Data(), &stepValue, sizeof(int), cudaMemcpyHostToDevice, stream.Get()), "step");

    kernels::AugmentSettings plain;
    const HostBatch clean = runBatch(assembler, stepValue, step.Data(), plain, stream);
    const double firstBatchSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double rowsError = expectedRowsError(pack, clean, layout);

    kernels::AugmentSettings jitterOnly;
    jitterOnly.Enabled = 1;
    jitterOnly.NoiseProbability = 0.0f;
    jitterOnly.MirrorProbability = 0.0f;
    jitterOnly.DraftProbability = 0.0f;
    jitterOnly.JitterProbability = 1.0f;
    jitterOnly.TimingHiddenProbability = 0.0f;
    jitterOnly.Seed = 99;
    const HostBatch jittered = runBatch(assembler, stepValue, step.Data(), jitterOnly, stream);
    const double jitterWorst = jitterError(pack, jittered, layout);
    const auto jitteredWindows = std::ranges::count_if(jittered.States, [](const kernels::WindowState& state) { return (state.Flags & kernels::WINDOW_JITTER) != 0; });

    kernels::AugmentSettings noiseOnly = jitterOnly;
    noiseOnly.JitterProbability = 0.0f;
    noiseOnly.NoiseProbability = 1.0f;
    const HostBatch noisy = runBatch(assembler, stepValue, step.Data(), noiseOnly, stream);
    double sum = 0.0;
    double squares = 0.0;
    size_t count = 0;

    for(size_t i = 0; i < noisy.Inputs.size(); ++i)
    {
        if(static_cast<int>(i % layout.InputStride) >= config::N_MFCC) continue;

        const double delta = noisy.Inputs[i] - clean.Inputs[i];
        sum += delta;
        squares += delta * delta;
        ++count;
    }

    const double noiseMean = sum / count;
    const double noiseStd = std::sqrt(squares / count - noiseMean * noiseMean);

    halfAssembler.Prepare(stepValue, stream.Get());
    halfAssembler.Record(step.Data(), plain, stream.Get());
    std::vector<__half> halves(clean.Inputs.size());
    gpu::ThrowIfFailed(cudaMemcpyAsync(halves.data(), halfAssembler.Inputs(), halves.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream.Get()), "download half inputs");
    stream.Synchronize();
    double halfError = 0.0;

    for(size_t i = 0; i < halves.size(); ++i) halfError = std::max(halfError, std::abs(static_cast<double>(__half2float(halves[i])) - clean.Inputs[i]) / std::max(1.0, std::abs(static_cast<double>(clean.Inputs[i]))));

    constexpr const char* PLACEMENTS[] = {"automatic", "device", "pinned host", "streamed"};
    std::cout << std::format("dataset {} ({:.1f} MB on device, upload {:.3f} s), time to first batch {:.3f} s\n", PLACEMENTS[static_cast<int>(dataset.Placement())], dataset.DeviceBytes() / 1e6, dataset.UploadSeconds(), firstBatchSeconds);
    std::cout << std::format("input rows max error {:.3e}, jitter max error {:.3e} over {} windows, noise mean {:.2e} std {:.5f}, fp16 max relative error {:.2e}\n", rowsError, jitterWorst, jitteredWindows, noiseMean, noiseStd, halfError);
    std::cout << std::format("shuffled training batch staged in {:.2f} ms\n", stagingMilliseconds);
    checker.Expect(rowsError <= 1e-6, "gathered rows equal MFCC dequantisation + ConditioningEncoder + global and style rows");
    checker.Expect(jitteredWindows == BATCH && jitterWorst <= 2e-5, "timing jitter matches osu-lstm augTimingJitter");
    checker.Expect(std::abs(noiseMean) < 2e-4 && std::abs(noiseStd - config::NOISE_SIGMA) < 5e-4, "noise is N(0, 0.01)");
    checker.Expect(halfError <= 1e-3, "fp16 inputs within half precision of fp32");
    return checker.Finish("batch inputs");
}
