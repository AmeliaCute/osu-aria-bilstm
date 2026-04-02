#pragma once

#include <model/ParameterLayout.hpp>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace osubilstm::model
{
    struct LegacyDirection
    {
        int InputSize = 0;
        std::vector<float> Weights;
        std::vector<float> Bias;
    };

    struct LegacyModel
    {
        int Hidden = config::HIDDEN_SIZE;
        std::vector<LegacyDirection> Directions;
        std::vector<float> HeadWeights;
        std::vector<float> HeadBias;
        std::vector<float> MfccMean;
        std::vector<float> MfccStdDev;
    };

    LegacyModel InitialRhythmModel(const ModelShape& shape, uint32_t seed);
    LegacyModel LoadOsuLstmRhythm(const std::filesystem::path& path);
    std::vector<float> ImportLegacy(const LegacyModel& legacy, const ParameterLayout& layout);
    LegacyModel ExportLegacy(const std::vector<float>& parameters, const ParameterLayout& layout, int inputRows);
    void InitializeFullHead(const ParameterLayout& layout, uint32_t seed, std::vector<float>& parameters);
}
