#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace osubilstm::infer
{
    using WeightMap = std::map<std::string, double>;

    struct TimeRange
    {
        double StartMs = 0.0;
        double EndMs = 0.0;

        bool Contains(double timeMs) const { return timeMs >= StartMs && timeMs < EndMs; }
    };

    struct Segment
    {
        TimeRange Range;
        std::optional<double> Intensity;
        std::optional<bool> Kiai;
        std::optional<double> Density;
        std::optional<double> Stars;
        std::optional<double> Creativity;
        WeightMap Tags;
        WeightMap Descriptors;
    };

    struct Plan
    {
        WeightMap Tags;
        WeightMap Descriptors;
        std::vector<Segment> Segments;
        std::vector<TimeRange> Regenerate;
    };

    double ParseTimecode(std::string_view text);
    TimeRange ParseTimeRange(std::string_view text);
    std::vector<TimeRange> ParseTimeRanges(std::string_view text);
    double ParseIntensity(std::string_view text);
    WeightMap ParseTags(std::string_view text);
    WeightMap ParseDescriptors(std::string_view text);
    Segment ParseSegment(std::string_view text);
    Plan LoadPlan(const std::filesystem::path& path);
    std::string FormatTimecode(double timeMs);
    std::string DescribeSegment(const Segment& segment);
}
