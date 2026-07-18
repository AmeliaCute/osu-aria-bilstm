#pragma once

#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <data/WindowSampler.hpp>
#include <gpu/BlasLt.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Metrics.hpp>
#include <model/BiLstmModel.hpp>
#include <pack/PackReader.hpp>
#include <train/Checkpoint.hpp>
#include <train/Report.hpp>
#include <train/Trainer.hpp>

#include <atomic>
#include <chrono>
#include <optional>
#include <vector>

namespace osubilstm::train
{
    struct SharedResources
    {
        const TrainOptions& Options;
        const pack::PackReader& Pack;
        const data::DeviceDataset& Dataset;
        const gpu::BlasLt& Blas;
        const gpu::Stream& Stream;
        const std::atomic<bool>& StopRequested;
    };

    struct ValidationPass
    {
        kernels::AugmentSettings Augment;
        gpu::Graph Graph;
    };

    class StageRunner
    {
        public:
        StageRunner(const SharedResources& shared, Stage stage, const std::optional<Checkpoint>& resume, const std::vector<float>& initialParameters);

        RunOutcome Run();

        private:
        using Clock = std::chrono::steady_clock;

        const SharedResources& shared;
        Stage stage;
        model::ModelShape shape;
        Progress progress;
        int epochs;
        data::WindowSampler sampler;
        std::vector<kernels::WindowRef> epochWindows;
        std::vector<kernels::WindowRef> validationWindows;
        int stepsPerEpoch;
        double positiveWeight;
        model::BiLstmModel bilstm;
        size_t trainCapacity;
        data::BatchAssembler trainAssembler;
        data::BatchAssembler validationAssembler;
        gpu::DeviceBuffer<kernels::MetricTotals> trainTotals;
        gpu::DeviceBuffer<kernels::MetricTotals> validationTotals;
        gpu::DeviceBuffer<int> validationStep;
        kernels::AugmentSettings trainAugment;
        gpu::Graph trainGraph;
        std::vector<ValidationPass> validationPasses;
        Clock::time_point lastSave;
        double stepSeconds = 0.0;

        static model::ModelShape shapeFor(Stage stage);
        static data::SamplerOptions samplerOptions(const TrainOptions& options);
        model::ModelOptions modelOptions() const;
        kernels::BatchLayout batchLayout() const;
        std::string name() const;
        std::filesystem::path checkpointPath(const char* kind) const;
        void selectValidationWindows();
        void captureGraphs();
        void recordValidationPass(ValidationPass& pass, kernels::MetricTotals* totals);
        bool trainEpoch();
        void logProgress(int step, int loggedSteps, double seconds);
        ValidationResult validate();
        void finishEpoch(const ValidationResult& result);
        void save(const char* kind, const Progress& state);
    };
}
