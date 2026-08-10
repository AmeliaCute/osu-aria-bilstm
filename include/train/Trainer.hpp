#pragma once

#include <core/Config.hpp>
#include <data/DeviceDataset.hpp>

#include <atomic>
#include <cstdint>
#include <filesystem>

namespace osubilstm::train
{
    struct TrainOptions
    {
        std::filesystem::path PackDirectory;
        std::filesystem::path RunDirectory;
        std::filesystem::path InitCheckpoint;
        int RhythmEpochs = 3;
        int FullEpochs = 20;
        int Batch = config::BATCH_SIZE;
        int Window = config::WINDOW_SIZE;
        float RhythmLearningRate = static_cast<float>(config::LEARNING_RATE);
        float FullLearningRate = static_cast<float>(config::LEARNING_RATE);
        float WeightDecay = static_cast<float>(config::WEIGHT_DECAY);
        float ClipNorm = static_cast<float>(config::GRAD_CLIP);
        int WarmupSteps = config::WARMUP_STEPS;
        int ValidationWindows = 4096;
        int LogEvery = 200;
        int SaveMinutes = 15;
        int Patience = config::PATIENCE;
        int MaxDiffs = 0;
        uint32_t Seed = 42;
        bool BalanceStyle = true;
        data::Residency Placement = data::Residency::Automatic;
    };

    enum class RunOutcome
    {
        Finished,
        Interrupted
    };

    RunOutcome RunTraining(const TrainOptions& options, const std::atomic<bool>& stopRequested);
}
