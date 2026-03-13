#pragma once

#include <pack/PackWriter.hpp>
#include <pack/Statistics.hpp>

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace osubilstm::pack
{
    struct BuildOptions
    {
        std::vector<std::filesystem::path> Inputs;
        std::filesystem::path Output;
        std::filesystem::path StatisticsFrom;
        std::vector<std::string> OnlySets;
        int Workers = 0;
        int GpuEngines = 2;
        int StatisticsSets = 256;
        int Limit = 0;
    };

    struct BuildReport
    {
        PackSummary Summary;
        size_t FoundSets = 0;
        size_t PackedSets = 0;
        uint32_t DroppedDiffs = 0;
        double Seconds = 0.0;
        std::vector<std::string> Failures;
    };

    using ProgressCallback = std::function<void(size_t done, size_t total, const std::string& stage)>;

    std::vector<std::filesystem::path> FindArchives(const BuildOptions& options);
    BuildReport BuildPack(const BuildOptions& options, const ProgressCallback& progress);
}
