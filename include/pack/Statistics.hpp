#pragma once

#include <core/Config.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>

namespace osubilstm::pack
{
    struct MfccStatistics
    {
        std::array<double, config::N_MFCC> Mean{};
        std::array<double, config::N_MFCC> StdDev{};
    };

    class WelfordAccumulator
    {
        public:
        void Add(std::span<const float> frames);
        void Merge(const WelfordAccumulator& other);
        MfccStatistics Finish() const;

        uint64_t Count() const { return count; }

        private:
        uint64_t count = 0;
        std::array<double, config::N_MFCC> mean{};
        std::array<double, config::N_MFCC> squares{};
    };

    struct QuantizationTally
    {
        uint64_t Values = 0;
        uint64_t Clipped = 0;
        double SquaredError = 0.0;

        void Merge(const QuantizationTally& other);
    };

    void Quantize(std::span<const float> frames, const MfccStatistics& statistics, std::span<int8_t> quantized, QuantizationTally& tally);
    float Dequantize(int8_t value);
    MfccStatistics LoadStatisticsJson(const std::filesystem::path& path);
    void SaveStatisticsJson(const MfccStatistics& statistics, const std::filesystem::path& path);
}
