#include <data/BatchAssembler.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Metrics.hpp>
#include <model/BiLstmModel.hpp>
#include <pack/PackReader.hpp>
#include <train/Checkpoint.hpp>
#include <train/Evaluator.hpp>

#include <algorithm>
#include <random>

namespace osubilstm::train
{
    namespace
    {
        constexpr uint32_t SUBSET_SEED = 1234;
        constexpr size_t BLAS_WORKSPACE_BYTES = 32u << 20;
        constexpr size_t EVALUATION_RESERVE_BYTES = 2ull << 30;

        data::SamplerOptions samplerOptions(const EvaluationOptions& options, data::Split part)
        {
            data::SamplerOptions sampling;
            sampling.Part = part;
            sampling.Window = options.Window;
            sampling.Seed = options.Seed;
            sampling.BalanceStyle = true;
            sampling.Shuffle = part == data::Split::Train;
            return sampling;
        }

        std::vector<kernels::WindowRef> chooseWindows(const pack::PackReader& pack, const EvaluationOptions& options)
        {
            data::WindowSampler sampler(pack, samplerOptions(options, options.Part));
            std::vector<kernels::WindowRef> windows = options.Epoch >= 0 ? sampler.Epoch(static_cast<uint32_t>(options.Epoch)) : sampler.NextEpoch();

            if(options.Epoch < 0) std::shuffle(windows.begin(), windows.end(), std::mt19937(SUBSET_SEED));

            windows.resize(std::min(windows.size(), static_cast<size_t>(options.Windows / options.Batch * options.Batch)));
            return windows;
        }

        kernels::AugmentSettings augmentFor(const EvaluationOptions& options, bool full)
        {
            kernels::AugmentSettings augment;
            augment.Enabled = options.Augment ? 1 : 0;
            augment.Seed = options.Seed;
            augment.ForceDraft = options.Draft ? 1 : 0;
            augment.ForceContext = options.Draft ? 1 : 0;
            augment.ForceTimingHidden = options.TimingHidden ? 1 : 0;
            augment.DraftProbability = full ? augment.DraftProbability : 0.0f;
            augment.TimingHiddenProbability = full ? augment.TimingHiddenProbability : 0.0f;
            return augment;
        }
    }

    ValidationResult Evaluate(const EvaluationOptions& options)
    {
        const Checkpoint checkpoint = LoadCheckpoint(options.CheckpointPath);
        const bool full = checkpoint.Shape.OutputRows > 1;
        const pack::PackReader pack(options.PackDirectory);
        const data::DeviceDataset dataset(pack, options.PackDirectory, options.Placement, EVALUATION_RESERVE_BYTES);
        const std::vector<kernels::WindowRef> windows = chooseWindows(pack, options);
        const double positiveWeight = data::WindowSampler(pack, samplerOptions(options, data::Split::Train)).PositiveWeight();
        const gpu::BlasLt blas(BLAS_WORKSPACE_BYTES);
        const gpu::Stream stream;
        model::ModelOptions modelOptions;
        modelOptions.Shape = checkpoint.Shape;
        modelOptions.Loss = full ? kernels::LossMode::Full : kernels::LossMode::Rhythm;
        modelOptions.Batch = options.Batch;
        modelOptions.Window = options.Window;
        model::BiLstmModel bilstm(modelOptions, blas);
        bilstm.SetParameters(checkpoint.Parameters);
        kernels::BatchLayout layout;
        layout.Batch = options.Batch;
        layout.Window = options.Window;
        layout.InputRows = checkpoint.Shape.InputRows;
        layout.InputStride = checkpoint.Shape.InputStride;
        data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float16, std::max<size_t>(windows.size(), 1));
        assembler.SetWindows(windows, stream.Get());
        gpu::DeviceBuffer<kernels::MetricTotals> totals(1);
        gpu::DeviceBuffer<int> step(1);
        gpu::ThrowIfFailed(cudaMemsetAsync(totals.Data(), 0, totals.Bytes(), stream.Get()), "clear totals");
        gpu::ThrowIfFailed(cudaMemsetAsync(step.Data(), 0, sizeof(int), stream.Get()), "clear step");
        const kernels::AugmentSettings augment = augmentFor(options, full);
        kernels::MetricsView view;
        view.Batch = options.Batch;
        view.Window = options.Window;
        view.OutputRows = checkpoint.Shape.OutputRows;
        view.Logits = bilstm.DeviceLogits();
        view.Bias = bilstm.DeviceHeadBias();
        view.Targets = assembler.Targets();
        view.States = assembler.States();
        view.Totals = totals.Data();

        for(int s = 0; s < static_cast<int>(windows.size()) / options.Batch; ++s)
        {
            assembler.Prepare(s, stream.Get());
            assembler.Record(step.Data(), augment, stream.Get());
            bilstm.RecordForward(assembler.Inputs(), false, stream.Get());
            bilstm.RecordLoss(assembler.Targets(), assembler.States(), static_cast<float>(positiveWeight), stream.Get());
            kernels::LaunchAccumulateLosses(bilstm.DeviceWindowLosses(), options.Batch, totals.Data(), stream.Get());
            kernels::LaunchFrameMetrics(view, stream.Get());
            kernels::LaunchIncrement(step.Data(), stream.Get());
        }

        stream.Synchronize();
        kernels::MetricTotals host{};
        gpu::ThrowIfFailed(cudaMemcpy(&host, totals.Data(), sizeof(host), cudaMemcpyDeviceToHost), "download totals");
        return Summarize(std::span(&host, 1));
    }
}
