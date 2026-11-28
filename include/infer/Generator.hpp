#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <infer/Plan.hpp>
#include <infer/Tempo.hpp>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace osubilstm::infer
{
    struct GenerateOptions
    {
        std::filesystem::path AudioPath;
        std::filesystem::path CheckpointPath;
        std::filesystem::path PackDirectory;
        std::filesystem::path OutputDirectory;
        double Stars = 5.0;
        std::optional<double> CircleSize;
        std::optional<double> ApproachRate;
        std::optional<double> OverallDifficulty;
        std::optional<double> HpDrainRate;
        std::optional<double> SliderMultiplier;
        std::optional<double> Density;
        std::optional<double> SliderShare;
        std::optional<double> TripletShare;
        std::optional<double> StreamShare;
        std::optional<double> SpacingPx;
        std::map<std::string, double> Descriptors;
        WeightMap Tags;
        std::vector<Segment> Segments;
        std::optional<std::filesystem::path> EditPath;
        std::vector<TimeRange> Regenerate;
        std::optional<double> ContinueFromMs;
        int ContinueBars = 4;
        bool KeepRhythm = false;
        std::optional<double> Bpm;
        std::optional<double> OffsetMs;
        double Creativity = 0.5;
        int ReviewRounds = 2;
        int PlacementRounds = 1;
        int Candidates = 4;
        int Batch = 32;
        uint32_t Seed = static_cast<uint32_t>(std::random_device{}());
        std::string Title;
        std::string Artist;
        std::string Creator;
        std::string Version;
        bool WriteOsz = true;
    };

    struct GenerateReport
    {
        std::filesystem::path OsuPath;
        std::filesystem::path OszPath;
        std::vector<TempoSection> Sections;
        int KiaiRanges = 0;
        int Circles = 0;
        int Sliders = 0;
        int Spinners = 0;
        double Threshold = 0.0;
        double Density = 0.0;
        int ReviewedSpans = 0;
        int ImprovedSpans = 0;
        int ReusedPatterns = 0;
        bool StyleFromMusic = false;
        double MeanLogProbability = 0.0;
    };

    using ProgressLog = std::function<void(const std::string&)>;

    GenerateReport Generate(const GenerateOptions& options, const ProgressLog& log);
}
