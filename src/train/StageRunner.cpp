#include <gpu/Check.hpp>
#include <train/StageRunner.hpp>

#include <algorithm>
#include <format>
#include <fstream>
#include <iostream>
#include <random>

namespace osubilstm::train
{
    namespace
    {
        constexpr uint32_t VALIDATION_SEED = 1234;
        constexpr double WINDOW_TABLE_MARGIN = 1.05;
        constexpr float DROPOUT = config::DROPOUT_RATE;

        std::vector<kernels::WindowRef> validationWindowsFor(const SharedResources& shared)
        {
            data::SamplerOptions options;
            options.Part = data::Split::Validation;
            options.Window = shared.Options.Window;
            options.Shuffle = false;
            data::WindowSampler sampler(shared.Pack, options);
            std::vector<kernels::WindowRef> windows = sampler.NextEpoch();
            std::mt19937 random(VALIDATION_SEED);
            std::shuffle(windows.begin(), windows.end(), random);
            const size_t wanted = static_cast<size_t>(std::max(shared.Options.ValidationWindows / shared.Options.Batch, 1) * shared.Options.Batch);
            windows.resize(std::min(windows.size() / shared.Options.Batch * shared.Options.Batch, wanted));
            return windows;
        }

        kernels::AugmentSettings evaluationMode(int draft, int context, int timingHidden)
        {
            constexpr int HIDE_KNOBS_WITH_TIMING = 1;
            kernels::AugmentSettings augment;
            augment.ForceDraft = draft;
            augment.ForceContext = context;
            augment.ForceTimingHidden = timingHidden;
            augment.ForceKnobsHidden = timingHidden * HIDE_KNOBS_WITH_TIMING;
            return augment;
        }
    }

    StageRunner::StageRunner(const SharedResources& resources, Stage phase, const std::optional<Checkpoint>& resume, const std::vector<float>& initialParameters)
        : shared(resources), stage(phase), shape(resume ? resume->Shape : shapeFor(phase)), progress(resume ? resume->State : Progress{phase}), epochs(phase == Stage::Rhythm ? resources.Options.RhythmEpochs : resources.Options.FullEpochs), sampler(resources.Pack, samplerOptions(resources.Options)), epochWindows(sampler.Epoch(progress.Epoch)), validationWindows(validationWindowsFor(resources)), stepsPerEpoch(static_cast<int>(epochWindows.size()) / resources.Options.Batch), positiveWeight(sampler.PositiveWeight()), bilstm(modelOptions(), resources.Blas), trainCapacity(static_cast<size_t>(static_cast<double>(epochWindows.size()) * WINDOW_TABLE_MARGIN)), trainAssembler(resources.Dataset, batchLayout(), kernels::Precision::Float16, trainCapacity), validationAssembler(resources.Dataset, batchLayout(), kernels::Precision::Float16, std::max<size_t>(validationWindows.size(), 1)), trainTotals(1), validationTotals(3), validationStep(1), lastSave(Clock::now())
    {
        if(stepsPerEpoch == 0) throw std::runtime_error("not enough training windows for one batch");
        if(validationWindows.empty()) throw std::runtime_error("no validation windows");

        bilstm.SetParameters(resume ? resume->Parameters : initialParameters);

        if(resume) bilstm.RestoreOptimizer(resume->FirstMoment, resume->SecondMoment, resume->Scalars);

        trainAugment.Enabled = 1;
        trainAugment.Seed = resources.Options.Seed;
        trainAugment.DraftProbability = phase == Stage::Rhythm ? 0.0f : trainAugment.DraftProbability;
        trainAugment.TimingHiddenProbability = phase == Stage::Rhythm ? 0.0f : trainAugment.TimingHiddenProbability;
        validationAssembler.SetWindows(validationWindows, resources.Stream.Get());

        validationPasses.push_back({evaluationMode(0, 0, 0), gpu::Graph()});

        if(phase == Stage::Full) validationPasses.push_back({evaluationMode(0, 0, 1), gpu::Graph()});
        if(phase == Stage::Full) validationPasses.push_back({evaluationMode(1, 1, 0), gpu::Graph()});

        captureGraphs();
        std::cout << std::format("[{}] {} train windows per epoch ({} steps of {}), {} validation windows, {} epochs, positive weight {:.1f}, {} parameters\n", name(), epochWindows.size(), stepsPerEpoch, resources.Options.Batch, validationWindows.size(), epochs, positiveWeight, bilstm.Layout().Count());
    }

    model::ModelShape StageRunner::shapeFor(Stage phase)
    {
        return phase == Stage::Rhythm ? model::ModelShape{} : model::FullModelShape();
    }

    data::SamplerOptions StageRunner::samplerOptions(const TrainOptions& options)
    {
        data::SamplerOptions sampling;
        sampling.Part = data::Split::Train;
        sampling.Window = options.Window;
        sampling.Seed = options.Seed;
        sampling.BalanceStyle = options.BalanceStyle;
        sampling.MaxDiffs = options.MaxDiffs;
        return sampling;
    }

    model::ModelOptions StageRunner::modelOptions() const
    {
        const TrainOptions& options = shared.Options;
        model::ModelOptions result;
        result.Shape = shape;
        result.Loss = stage == Stage::Rhythm ? kernels::LossMode::Rhythm : kernels::LossMode::Full;
        result.Dropout = DROPOUT;
        result.Clip = model::ClipMode::Global;
        result.DecayWeights = stage == Stage::Full;
        result.Batch = options.Batch;
        result.Window = options.Window;
        result.Seed = options.Seed;
        result.Optimizer.PeakLearningRate = stage == Stage::Rhythm ? options.RhythmLearningRate : options.FullLearningRate;
        result.Optimizer.TotalSteps = std::max(1, epochs * stepsPerEpoch);
        result.Optimizer.WeightDecay = stage == Stage::Full ? options.WeightDecay : 0.0f;
        result.Optimizer.ClipNorm = options.ClipNorm;
        result.Optimizer.WarmupSteps = options.WarmupSteps;
        return result;
    }

    kernels::BatchLayout StageRunner::batchLayout() const
    {
        kernels::BatchLayout layout;
        layout.Batch = shared.Options.Batch;
        layout.Window = shared.Options.Window;
        layout.InputRows = shape.InputRows;
        layout.InputStride = shape.InputStride;
        return layout;
    }

    std::string StageRunner::name() const
    {
        return stage == Stage::Rhythm ? "rhythm" : "full";
    }

    std::filesystem::path StageRunner::checkpointPath(const char* kind) const
    {
        return shared.Options.RunDirectory / std::format("{}_{}.ckpt", name(), kind);
    }

    void StageRunner::recordValidationPass(ValidationPass& pass, kernels::MetricTotals* totals)
    {
        const cudaStream_t stream = shared.Stream.Get();
        pass.Graph.Capture(stream, [&] {
            validationAssembler.Record(validationStep.Data(), pass.Augment, stream);
            bilstm.RecordForward(validationAssembler.Inputs(), false, stream);
            bilstm.RecordLoss(validationAssembler.Targets(), validationAssembler.States(), static_cast<float>(positiveWeight), stream);
            kernels::LaunchAccumulateLosses(bilstm.DeviceWindowLosses(), shared.Options.Batch, totals, stream);
            kernels::MetricsView view;
            view.Batch = shared.Options.Batch;
            view.Window = shared.Options.Window;
            view.OutputRows = shape.OutputRows;
            view.Logits = bilstm.DeviceLogits();
            view.Bias = bilstm.DeviceHeadBias();
            view.Targets = validationAssembler.Targets();
            view.States = validationAssembler.States();
            view.Totals = totals;
            kernels::LaunchFrameMetrics(view, stream);
            kernels::LaunchIncrement(validationStep.Data(), stream); });
    }

    void StageRunner::captureGraphs()
    {
        const cudaStream_t stream = shared.Stream.Get();
        trainGraph.Capture(stream, [&] {
            trainAssembler.Record(bilstm.StepCounter(), trainAugment, stream);
            bilstm.RecordForward(trainAssembler.Inputs(), true, stream);
            bilstm.RecordLoss(trainAssembler.Targets(), trainAssembler.States(), static_cast<float>(positiveWeight), stream);
            bilstm.RecordBackward(true, stream);
            bilstm.RecordOptimizer(stream);
            kernels::LaunchAccumulateLosses(bilstm.DeviceWindowLosses(), shared.Options.Batch, trainTotals.Data(), stream); });

        for(size_t p = 0; p < validationPasses.size(); ++p) recordValidationPass(validationPasses[p], validationTotals.Data() + p);
    }

    RunOutcome StageRunner::Run()
    {
        std::cout << std::format("[{}] starting at epoch {} / {}, step {}\n", name(), progress.Epoch + 1, epochs, bilstm.Scalars().Step);

        for(; static_cast<int>(progress.Epoch) < epochs && !progress.Finished; ++progress.Epoch)
        {
            if(epochWindows.empty()) epochWindows = sampler.Epoch(progress.Epoch);

            trainAssembler.SetWindows(std::span(epochWindows).first(std::min(epochWindows.size(), trainCapacity)), shared.Stream.Get());
            epochWindows.clear();

            if(!trainEpoch())
            {
                save("last", progress);
                std::cout << std::format("[{}] interrupted, saved {}\n", name(), checkpointPath("last").string());
                return RunOutcome::Interrupted;
            }

            finishEpoch(validate());
        }

        progress.Finished = 1;
        save("last", progress);
        std::cout << std::format("[{}] finished, best score {:.4f} in {}\n", name(), progress.BestScore, checkpointPath("best").string());
        return RunOutcome::Finished;
    }

    bool StageRunner::trainEpoch()
    {
        const cudaStream_t stream = shared.Stream.Get();
        const int endStep = static_cast<int>(progress.EpochStartStep) + stepsPerEpoch;
        int step = bilstm.Scalars().Step;
        int loggedFrom = step;
        auto logStart = Clock::now();
        gpu::ThrowIfFailed(cudaMemsetAsync(trainTotals.Data(), 0, trainTotals.Bytes(), stream), "clear train totals");

        while(step < endStep)
        {
            if(shared.StopRequested.load()) break;

            trainAssembler.Prepare(step, stream);
            trainGraph.Launch(stream);
            ++step;

            if((step - static_cast<int>(progress.EpochStartStep)) % shared.Options.LogEvery != 0 && step != endStep) continue;

            shared.Stream.Synchronize();
            const auto now = Clock::now();
            logProgress(step, step - loggedFrom, std::chrono::duration<double>(now - logStart).count());
            gpu::ThrowIfFailed(cudaMemsetAsync(trainTotals.Data(), 0, trainTotals.Bytes(), stream), "clear train totals");
            loggedFrom = step;
            logStart = now;

            if(std::chrono::duration<double>(now - lastSave).count() >= 60.0 * shared.Options.SaveMinutes) save("last", progress);
        }

        shared.Stream.Synchronize();
        return step >= endStep;
    }

    void StageRunner::logProgress(int step, int loggedSteps, double seconds)
    {
        if(loggedSteps <= 0) return;

        kernels::MetricTotals totals{};
        gpu::ThrowIfFailed(cudaMemcpy(&totals, trainTotals.Data(), sizeof(totals), cudaMemcpyDeviceToHost), "download train totals");
        std::array<double, kernels::LOSS_TERMS> terms{};

        for(int k = 0; k < kernels::LOSS_TERMS; ++k) terms[k] = MeanTerm(totals, k);

        const model::DeviceScalars scalars = bilstm.Scalars();
        const double current = seconds / loggedSteps;
        stepSeconds = stepSeconds > 0.0 ? 0.9 * stepSeconds + 0.1 * current : current;
        const int stepInEpoch = step - static_cast<int>(progress.EpochStartStep);
        const double remaining = stepSeconds * ((epochs - static_cast<int>(progress.Epoch) - 1) * static_cast<double>(stepsPerEpoch) + stepsPerEpoch - stepInEpoch);
        std::cout << std::format("[{}] epoch {}/{}  step {}/{}  lr {:.2e}  {}  {:.0f} win/s  {:.1f} ms/step  scale {:.0f}  eta {}\n", name(), progress.Epoch + 1, epochs, stepInEpoch, stepsPerEpoch, scalars.LearningRate, FormatTerms(stage, terms), shared.Options.Batch / current, 1000.0 * current, scalars.LossScale, FormatDuration(remaining)) << std::flush;
    }

    ValidationResult StageRunner::validate()
    {
        const cudaStream_t stream = shared.Stream.Get();
        const int steps = static_cast<int>(validationWindows.size()) / shared.Options.Batch;
        const auto start = Clock::now();
        gpu::ThrowIfFailed(cudaMemsetAsync(validationTotals.Data(), 0, validationTotals.Bytes(), stream), "clear validation totals");

        for(ValidationPass& pass : validationPasses)
        {
            gpu::ThrowIfFailed(cudaMemsetAsync(validationStep.Data(), 0, sizeof(int), stream), "reset validation step");

            for(int s = 0; s < steps; ++s)
            {
                validationAssembler.Prepare(s, stream);
                pass.Graph.Launch(stream);
            }
        }

        shared.Stream.Synchronize();
        std::vector<kernels::MetricTotals> totals(validationTotals.Size());
        gpu::ThrowIfFailed(cudaMemcpy(totals.data(), validationTotals.Data(), validationTotals.Bytes(), cudaMemcpyDeviceToHost), "download validation totals");
        const ValidationResult result = Summarize(std::span(totals).first(validationPasses.size()));
        std::cout << std::format("[{}] validation epoch {} ({:.1f} s): {}\n", name(), progress.Epoch + 1, std::chrono::duration<double>(Clock::now() - start).count(), FormatValidation(stage, result));
        return result;
    }

    void StageRunner::finishEpoch(const ValidationResult& result)
    {
        const double score = StageScore(stage, result);
        const bool improved = score > progress.BestScore;
        progress.StaleEpochs = improved ? 0 : progress.StaleEpochs + 1;
        progress.BestScore = std::max(progress.BestScore, score);
        progress.EpochStartStep = static_cast<uint64_t>(bilstm.Scalars().Step);
        std::ofstream(shared.Options.RunDirectory / "train.log", std::ios::app) << std::format("{} epoch {} score {:.5f}{} | {}\n", name(), progress.Epoch + 1, score, improved ? " best" : "", FormatValidation(stage, result));

        if(improved) save("best", progress);

        progress.Finished = static_cast<int>(progress.StaleEpochs) >= shared.Options.Patience ? 1 : 0;
        Progress next = progress;
        ++next.Epoch;
        save("last", next);

        if(progress.Finished) std::cout << std::format("[{}] no improvement for {} epochs, stopping early\n", name(), progress.StaleEpochs);
    }

    void StageRunner::save(const char* kind, const Progress& state)
    {
        SaveCheckpoint(checkpointPath(kind), CaptureCheckpoint(bilstm, state));
        lastSave = Clock::now();
    }
}
