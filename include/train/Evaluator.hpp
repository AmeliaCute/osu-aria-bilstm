#pragma once

#include <data/DeviceDataset.hpp>
#include <data/WindowSampler.hpp>
#include <train/Report.hpp>

#include <cstdint>
#include <filesystem>

namespace osubilstm::train
{
    struct EvaluationOptions
    {
        std::filesystem::path PackDirectory;
        std::filesystem::path CheckpointPath;
        data::Split Part = data::Split::Validation;
        int Windows = 4096;
        int Batch = config::BATCH_SIZE;
        int Window = config::WINDOW_SIZE;
        int Epoch = -1;
        bool Augment = false;
        bool TimingHidden = false;
        bool Draft = false;
        uint32_t Seed = 42;
        data::Residency Placement = data::Residency::Automatic;
    };

    ValidationResult Evaluate(const EvaluationOptions& options);
}
