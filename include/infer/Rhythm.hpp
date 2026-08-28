#pragma once

#include <infer/Tempo.hpp>
#include <vector>

namespace osubilstm::infer
{
    struct RhythmSettings
    {
        double Density = 1.6;
        double MinimumGapBeats = 0.25;
        int MaxDivisor = 8;
    };

    struct RhythmResult
    {
        std::vector<double> TimesMs;
        double Threshold = 0.0;
        double ActiveBeats = 0.0;
    };

    RhythmResult PickNoteTimes(const FrameOutputs& outputs, const std::vector<TempoSection>& sections, const RhythmSettings& settings);
}
