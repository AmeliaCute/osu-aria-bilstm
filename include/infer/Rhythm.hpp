#pragma once

#include <cstdint>
#include <infer/Tempo.hpp>
#include <vector>

namespace osubilstm::infer
{
    struct DensityRegion
    {
        int FirstFrame = 0;
        int EndFrame = 0;
        double Density = 1.6;
        int TargetCount = -1;
    };

    struct RhythmSettings
    {
        double Density = 1.6;
        double MinimumGapBeats = 0.25;
        int MaxDivisor = 8;
        double LogitNoise = 0.0;
        uint32_t NoiseSeed = 0;
        std::vector<DensityRegion> Regions;
    };

    struct RhythmResult
    {
        std::vector<double> TimesMs;
        double Threshold = 0.0;
        double ActiveBeats = 0.0;
    };

    RhythmResult PickNoteTimes(const FrameOutputs& outputs, const std::vector<TempoSection>& sections, const RhythmSettings& settings);
}
