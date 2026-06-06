#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <model/BiLstmModel.hpp>
#include <model/LegacyWeights.hpp>
#include <model/Widening.hpp>
#include <pack/PackReader.hpp>
#include <tests/SyntheticPack.hpp>

#include <cmath>
#include <format>
#include <iostream>
#include <vector>

namespace
{
    using namespace osubilstm;
    constexpr int WINDOW = 512;
    constexpr int PARITY_BATCH = 8;
    constexpr int TRAIN_BATCH = 16;
    constexpr int STEPS = 400;
    constexpr int AVERAGED_STEPS = 20;
    constexpr float POSITIVE_WEIGHT = 10.0f;
    constexpr int TRACKED[] = {kernels::LOSS_TOTAL, kernels::LOSS_BCE, kernels::LOSS_TYPE, kernels::LOSS_BEAT, kernels::LOSS_DOWNBEAT, kernels::LOSS_KIAI, kernels::LOSS_TEMPO, kernels::LOSS_DENSITY, kernels::LOSS_VOLUME, kernels::LOSS_ADDITIONS};
    constexpr const char* TRACKED_NAMES[] = {"total", "onset", "type", "beat", "downbeat", "kiai", "tempo", "density", "volume", "additions"};

    struct Fixture
    {
        std::filesystem::path Directory = tests::WriteSyntheticPack("osubilstm_stage_b");
        pack::PackReader Pack{Directory};
        data::DeviceDataset Dataset{Pack, Directory, data::Residency::Device, 0};
        gpu::BlasLt Blas{32u << 20};
        gpu::Stream Stream;
        std::vector<kernels::WindowRef> Windows;

        Fixture()
        {
            for(uint32_t start = 0; start + WINDOW <= tests::SYNTHETIC_FRAMES; start += 128) Windows.push_back({0, start});
        }
    };

    kernels::BatchLayout batchLayout(int batch, const model::ModelShape& shape)
    {
        kernels::BatchLayout layout;
        layout.Batch = batch;
        layout.Window = WINDOW;
        layout.InputRows = shape.InputRows;
        layout.InputStride = shape.InputStride;
        return layout;
    }

    model::ModelOptions parityOptions(const model::ModelShape& shape)
    {
        model::ModelOptions options;
        options.Shape = shape;
        options.Precision = kernels::Precision::Float32;
        options.Kernel = model::RecurrentKernel::Stepwise;
        options.Loss = shape.OutputRows > 1 ? kernels::LossMode::Full : kernels::LossMode::Rhythm;
        options.Batch = PARITY_BATCH;
        options.Window = WINDOW;
        options.Dropout = 0.0f;
        return options;
    }

    std::vector<float> forwardLogits(Fixture& fixture, const model::ModelShape& shape, const std::vector<float>& parameters)
    {
        model::BiLstmModel bilstm(parityOptions(shape), fixture.Blas);
        bilstm.SetParameters(parameters);
        data::BatchAssembler assembler(fixture.Dataset, batchLayout(PARITY_BATCH, shape), kernels::Precision::Float32, fixture.Windows.size());
        assembler.SetWindows(fixture.Windows, fixture.Stream.Get());
        assembler.Record(bilstm.StepCounter(), kernels::AugmentSettings{}, fixture.Stream.Get());
        bilstm.RecordForward(assembler.Inputs(), false, fixture.Stream.Get());
        fixture.Stream.Synchronize();
        return bilstm.Logits();
    }

    double wideningError(Fixture& fixture)
    {
        const model::ModelShape rhythmShape;
        const model::ModelShape fullShape = model::FullModelShape();
        const model::ParameterLayout rhythmLayout(rhythmShape);
        const std::vector<float> rhythm = model::ImportLegacy(model::InitialRhythmModel(rhythmShape, 5), rhythmLayout);
        const std::vector<float> widened = model::WidenParameters(rhythmLayout, rhythm, model::ParameterLayout(fullShape), 5);
        const std::vector<float> narrow = forwardLogits(fixture, rhythmShape, rhythm);
        const std::vector<float> wide = forwardLogits(fixture, fullShape, widened);
        double worst = 0.0;

        for(size_t column = 0; column < narrow.size(); ++column) worst = std::max(worst, static_cast<double>(std::abs(narrow[column] - wide[column * fullShape.OutputRows + config::OUT_NOTE])));

        return worst;
    }

    struct TermAverages
    {
        double Sum[kernels::LOSS_TERMS] = {};
        int Count[kernels::LOSS_TERMS] = {};

        void Add(const std::vector<float>& losses)
        {
            for(size_t k = 0; k < losses.size(); ++k)
            {
                if(losses[k] <= 0.0f) continue;

                Sum[k % kernels::LOSS_TERMS] += losses[k];
                ++Count[k % kernels::LOSS_TERMS];
            }
        }

        double Mean(int term) const { return Count[term] > 0 ? Sum[term] / Count[term] : 0.0; }
    };

    struct Evaluation
    {
        double BeatProbability = 0.0;
        double OffBeatProbability = 0.0;
        double TempoAccuracy = 0.0;
    };

    double sigmoid(double value)
    {
        return 1.0 / (1.0 + std::exp(-value));
    }

    Evaluation evaluate(Fixture& fixture, model::BiLstmModel& bilstm, data::BatchAssembler& assembler)
    {
        kernels::AugmentSettings hidden;
        hidden.ForceTimingHidden = 1;
        assembler.Record(bilstm.StepCounter(), hidden, fixture.Stream.Get());
        bilstm.RecordForward(assembler.Inputs(), false, fixture.Stream.Get());
        fixture.Stream.Synchronize();
        const std::vector<float> logits = bilstm.Logits();
        const std::vector<float> parameters = bilstm.Parameters();
        std::vector<kernels::FrameTarget> targets(static_cast<size_t>(TRAIN_BATCH) * WINDOW);
        gpu::ThrowIfFailed(cudaMemcpy(targets.data(), assembler.Targets(), targets.size() * sizeof(kernels::FrameTarget), cudaMemcpyDeviceToHost), "targets");
        const float* bias = parameters.data() + bilstm.Layout().HeadBias();
        double beat[2] = {};
        int beats[2] = {};
        int tempoHits = 0;

        for(int b = 0; b < TRAIN_BATCH; ++b)
        {
            for(int t = 0; t < WINDOW; ++t)
            {
                const kernels::FrameTarget& target = targets[static_cast<size_t>(b) * WINDOW + t];
                const float* row = logits.data() + (static_cast<size_t>(t) * TRAIN_BATCH + b) * config::OUT_FULL_SIZE;
                const int isBeat = (target.FrameFlags & kernels::FRAME_BEAT) ? 1 : 0;
                beat[isBeat] += sigmoid(row[config::OUT_BEAT] + bias[config::OUT_BEAT]);
                ++beats[isBeat];
                int best = 0;

                for(int k = 1; k < config::N_TEMPO_CLASSES; ++k) best = row[config::OUT_TEMPO + k] + bias[config::OUT_TEMPO + k] > row[config::OUT_TEMPO + best] + bias[config::OUT_TEMPO + best] ? k : best;

                tempoHits += best == target.TempoClass ? 1 : 0;
            }
        }

        return {beat[1] / std::max(beats[1], 1), beat[0] / std::max(beats[0], 1), static_cast<double>(tempoHits) / (TRAIN_BATCH * WINDOW)};
    }

    void train(Fixture& fixture, tests::Checker& checker)
    {
        const model::ModelShape shape = model::FullModelShape();
        model::ModelOptions options;
        options.Shape = shape;
        options.Loss = kernels::LossMode::Full;
        options.Clip = model::ClipMode::Global;
        options.Batch = TRAIN_BATCH;
        options.Window = WINDOW;
        options.Optimizer.TotalSteps = STEPS;
        options.Optimizer.WarmupSteps = 20;
        options.Optimizer.PeakLearningRate = 3e-3f;
        model::BiLstmModel bilstm(options, fixture.Blas);
        const model::ParameterLayout layout(shape);
        std::vector<float> parameters = model::ImportLegacy(model::InitialRhythmModel(shape, 3), layout);
        model::InitializeFullHead(layout, 3, parameters);
        bilstm.SetParameters(parameters);
        data::BatchAssembler assembler(fixture.Dataset, batchLayout(TRAIN_BATCH, shape), kernels::Precision::Float16, fixture.Windows.size());
        assembler.SetWindows(fixture.Windows, fixture.Stream.Get());
        kernels::AugmentSettings augment;
        augment.Enabled = 1;
        augment.Seed = 9;
        const cudaStream_t stream = fixture.Stream.Get();
        gpu::Graph step;
        step.Capture(stream, [&] {
            assembler.Record(bilstm.StepCounter(), augment, stream);
            bilstm.RecordForward(assembler.Inputs(), true, stream);
            bilstm.RecordLoss(assembler.Targets(), assembler.States(), POSITIVE_WEIGHT, stream);
            bilstm.RecordBackward(true, stream);
            bilstm.RecordOptimizer(stream); });
        TermAverages early;
        TermAverages late;
        const gpu::Event start(true);
        const gpu::Event stop(true);
        float milliseconds = 0.0f;

        for(int s = 0; s < STEPS; ++s)
        {
            start.Record(stream);
            step.Launch(stream);
            stop.Record(stream);
            stop.Synchronize();
            milliseconds += s >= AVERAGED_STEPS ? stop.MillisecondsSince(start) : 0.0f;

            if(s < AVERAGED_STEPS) early.Add(bilstm.WindowLosses());
            if(s >= STEPS - AVERAGED_STEPS) late.Add(bilstm.WindowLosses());
        }

        for(size_t k = 0; k < std::size(TRACKED); ++k) std::cout << std::format("{:>10}: {:.4f} -> {:.4f}\n", TRACKED_NAMES[k], early.Mean(TRACKED[k]), late.Mean(TRACKED[k]));

        const model::DeviceScalars scalars = bilstm.Scalars();
        const Evaluation result = evaluate(fixture, bilstm, assembler);
        std::cout << std::format("step {:.2f} ms (B {}, T {}), loss scale {}, beat p on beats {:.3f} off beats {:.3f}, tempo accuracy {:.3f}\n", milliseconds / (STEPS - AVERAGED_STEPS), TRAIN_BATCH, WINDOW, scalars.LossScale, result.BeatProbability, result.OffBeatProbability, result.TempoAccuracy);
        checker.Expect(scalars.AdamStep > STEPS * 9 / 10, "almost every step applied (no persistent overflow)");
        checker.Expect(late.Mean(kernels::LOSS_TOTAL) < 0.5 * early.Mean(kernels::LOSS_TOTAL), "total loss at least halves");
        checker.Expect(late.Mean(kernels::LOSS_BEAT) < 0.5 * early.Mean(kernels::LOSS_BEAT) && late.Mean(kernels::LOSS_TEMPO) < 0.5 * early.Mean(kernels::LOSS_TEMPO) && late.Mean(kernels::LOSS_KIAI) < 0.5 * early.Mean(kernels::LOSS_KIAI), "beat, tempo and kiai heads learn with hidden timing");
        checker.Expect(result.BeatProbability > 0.5 && result.OffBeatProbability < 0.2, "beats found from the audio alone");
        checker.Expect(result.TempoAccuracy > 0.95, "tempo class found from the audio alone");
    }
}

int main()
{
    tests::Checker checker;
    Fixture fixture;
    const double widening = wideningError(fixture);
    std::cout << std::format("stage A -> stage B widening: max onset logit difference {:.2e}\n", widening);
    checker.Expect(widening < 1e-4, "a widened stage A model gives the same onset logits");
    train(fixture, checker);
    std::filesystem::remove_all(fixture.Directory);
    return checker.Finish("stage b training");
}
