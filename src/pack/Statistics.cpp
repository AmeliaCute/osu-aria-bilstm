#include <pack/Statistics.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace osubilstm::pack
{
    void WelfordAccumulator::Add(std::span<const float> frames)
    {
        for(size_t offset = 0; offset < frames.size(); offset += config::N_MFCC)
        {
            ++count;
            const double inverse = 1.0 / static_cast<double>(count);

            for(int k = 0; k < config::N_MFCC; ++k)
            {
                const double value = frames[offset + k];
                const double delta = value - mean[k];
                mean[k] += delta * inverse;
                squares[k] += delta * (value - mean[k]);
            }
        }
    }

    void WelfordAccumulator::Merge(const WelfordAccumulator& other)
    {
        if(other.count == 0) return;

        if(count == 0)
        {
            *this = other;
            return;
        }

        const double total = static_cast<double>(count + other.count);

        for(int k = 0; k < config::N_MFCC; ++k)
        {
            const double delta = other.mean[k] - mean[k];
            mean[k] += delta * (static_cast<double>(other.count) / total);
            squares[k] += other.squares[k] + delta * delta * (static_cast<double>(count) * static_cast<double>(other.count) / total);
        }

        count += other.count;
    }

    MfccStatistics WelfordAccumulator::Finish() const
    {
        if(count == 0) throw std::runtime_error("no frames for MFCC statistics");

        MfccStatistics statistics;

        for(int k = 0; k < config::N_MFCC; ++k)
        {
            const double deviation = std::sqrt(squares[k] / static_cast<double>(count));
            statistics.Mean[k] = mean[k];
            statistics.StdDev[k] = deviation < 1e-9 ? 1.0 : deviation;
        }

        return statistics;
    }

    void QuantizationTally::Merge(const QuantizationTally& other)
    {
        Values += other.Values;
        Clipped += other.Clipped;
        SquaredError += other.SquaredError;
    }

    void Quantize(std::span<const float> frames, const MfccStatistics& statistics, std::span<int8_t> quantized, QuantizationTally& tally)
    {
        constexpr float SCALE = static_cast<float>(config::MFCC_QUANT_MAX / config::MFCC_CLIP_SIGMA);
        std::array<float, config::N_MFCC> mean{};
        std::array<float, config::N_MFCC> deviation{};

        for(int k = 0; k < config::N_MFCC; ++k) mean[k] = static_cast<float>(statistics.Mean[k]);
        for(int k = 0; k < config::N_MFCC; ++k) deviation[k] = statistics.StdDev[k] < 1e-9 ? 1.0f : static_cast<float>(statistics.StdDev[k]);

        for(size_t i = 0; i < frames.size(); ++i)
        {
            const int k = static_cast<int>(i % config::N_MFCC);
            const float z = (frames[i] - mean[k]) / deviation[k];
            const long level = std::lround(z * SCALE);
            const long clamped = std::clamp(level, -static_cast<long>(config::MFCC_QUANT_MAX), static_cast<long>(config::MFCC_QUANT_MAX));
            quantized[i] = static_cast<int8_t>(clamped);
            const double error = Dequantize(quantized[i]) - z;
            tally.SquaredError += error * error;
            tally.Clipped += clamped != level ? 1 : 0;
        }

        tally.Values += frames.size();
    }

    float Dequantize(int8_t value)
    {
        return static_cast<float>(value) * config::MFCC_DEQUANT_SCALE;
    }

    MfccStatistics LoadStatisticsJson(const std::filesystem::path& path)
    {
        std::ifstream file(path);

        if(!file) throw std::runtime_error("cannot open " + path.string());

        const nlohmann::json json = nlohmann::json::parse(file);
        const std::vector<double> mean = json.at("mean");
        const std::vector<double> deviation = json.at("stddev");

        if(mean.size() != config::N_MFCC || deviation.size() != config::N_MFCC) throw std::runtime_error("statistics must have 64 coefficients");

        MfccStatistics statistics;
        std::ranges::copy(mean, statistics.Mean.begin());
        std::ranges::copy(deviation, statistics.StdDev.begin());
        return statistics;
    }

    void SaveStatisticsJson(const MfccStatistics& statistics, const std::filesystem::path& path)
    {
        const nlohmann::json json = {{"mean", statistics.Mean}, {"stddev", statistics.StdDev}};
        std::ofstream file(path, std::ios::trunc);
        file << json.dump(2);

        if(!file) throw std::runtime_error("cannot write " + path.string());
    }
}
