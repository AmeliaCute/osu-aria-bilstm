#pragma once

#include <model/BiLstmModel.hpp>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace osubilstm::train
{
    enum class Stage : uint32_t
    {
        Rhythm,
        Full
    };

    struct Progress
    {
        Stage Phase = Stage::Rhythm;
        uint32_t Epoch = 0;
        uint64_t EpochStartStep = 0;
        double BestScore = -1e30;
        uint32_t StaleEpochs = 0;
        uint32_t Finished = 0;
    };

    struct Checkpoint
    {
        Progress State;
        model::ModelShape Shape;
        model::DeviceScalars Scalars{};
        std::vector<float> Parameters;
        std::vector<float> FirstMoment;
        std::vector<float> SecondMoment;
    };

    void SaveCheckpoint(const std::filesystem::path& path, const Checkpoint& checkpoint);
    Checkpoint LoadCheckpoint(const std::filesystem::path& path);
    Checkpoint CaptureCheckpoint(const model::BiLstmModel& model, const Progress& progress);
}
