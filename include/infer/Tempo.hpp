#pragma once

#include <infer/Predictor.hpp>
#include <vector>

namespace osubilstm::infer
{
    struct TempoSection
    {
        double StartMs = 0.0;
        double Bpm = 120.0;
        double OffsetMs = 0.0;
        int Meter = 4;
        double HeadBpm = 0.0;
        double BeatScore = 0.0;

        double BeatMs() const { return 60000.0 / Bpm; }
    };

    struct KiaiRange
    {
        double StartMs = 0.0;
        double EndMs = 0.0;
    };

    std::vector<TempoSection> DetectTempo(const FrameOutputs& outputs);
    std::vector<TempoSection> FitTempo(const FrameOutputs& outputs, double bpm);
    std::vector<KiaiRange> DetectKiai(const FrameOutputs& outputs, const std::vector<TempoSection>& sections);
    const TempoSection& SectionAt(const std::vector<TempoSection>& sections, double timeMs);
    double SnapToGrid(double timeMs, const std::vector<TempoSection>& sections, int maxDivisor);
    std::vector<double> BarLines(const std::vector<TempoSection>& sections, double durationMs);
}
