#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace osubilstm::osu
{
    enum class HitType : uint8_t
    {
        Circle,
        Slider,
        Spinner
    };

    struct TimingPoint
    {
        double OffsetMs = 0.0;
        double BeatLength = 500.0;
        int Meter = 4;
        int SampleSet = 0;
        int SampleIndex = 0;
        int Volume = 100;
        bool Uninherited = true;
        int Effects = 0;

        bool Kiai() const { return (Effects & 1) != 0; }

        double VelocityMultiplier() const { return Uninherited ? 1.0 : -100.0 / BeatLength; }
    };

    struct ControlPoint
    {
        double X = 0.0;
        double Y = 0.0;
    };

    struct HitObject
    {
        int X = 256;
        int Y = 192;
        int TimeMs = 0;
        HitType Type = HitType::Circle;
        int HitSound = 0;
        bool NewCombo = false;
        int ComboSkip = 0;
        char Curve = 'B';
        std::vector<ControlPoint> ControlPoints;
        int Slides = 1;
        double Length = 100.0;
        std::vector<int> EdgeSounds;
        std::vector<std::string> EdgeSets;
        int EndTimeMs = 0;
        std::string HitSample = "0:0:0:0:";
    };

    struct Beatmap
    {
        std::string AudioFilename;
        std::string SampleSet = "Normal";
        int Mode = 0;
        std::string Creator;
        std::string Version;
        int BeatmapId = 0;
        int BeatmapSetId = -1;
        double HpDrainRate = 5.0;
        double CircleSize = 4.0;
        double OverallDifficulty = 5.0;
        double ApproachRate = 8.0;
        double SliderMultiplier = 1.4;
        double SliderTickRate = 1.0;
        std::vector<TimingPoint> TimingPoints;
        std::vector<HitObject> HitObjects;

        double SliderVelocityAt(double timeMs) const;
    };

    Beatmap ParseBeatmap(std::string_view content);
}
