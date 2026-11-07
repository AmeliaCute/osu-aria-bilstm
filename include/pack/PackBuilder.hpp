#pragma once

#include <pack/MapDescriptors.hpp>
#include <pack/PackWriter.hpp>
#include <pack/SetLoader.hpp>
#include <pack/Statistics.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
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

    struct SetSource
    {
        std::string Name;
        std::function<std::vector<std::byte>()> Fetch;
        std::map<uint32_t, float> StarRatings;
        std::map<std::string, float> StarsByVersion;
        std::map<uint32_t, std::vector<TagVote>> Tags;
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

    int WorkerCount(int requested);
    std::vector<std::filesystem::path> FindArchives(const BuildOptions& options);
    std::vector<SetSource> FileSources(const std::vector<std::filesystem::path>& archives);
    MfccStatistics EstimateStatistics(const std::vector<SetSource>& sample, int workers, MfccEnginePool& pool, const ProgressCallback& progress);
    BuildReport BuildFromSources(const std::vector<SetSource>& sources, const std::filesystem::path& output, const MfccStatistics& statistics, int workers, MfccEnginePool& pool, const ProgressCallback& progress);
    BuildReport BuildPack(const BuildOptions& options, const ProgressCallback& progress);
    using TagVoteTable = std::map<uint32_t, std::vector<TagVote>>;

    PackSummary MergePacks(const std::vector<std::filesystem::path>& shards, const std::filesystem::path& output, const ProgressCallback& progress, const TagVoteTable& tags = {});
}
