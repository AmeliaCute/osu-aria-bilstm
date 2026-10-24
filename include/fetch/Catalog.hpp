#pragma once

#include <cstdint>
#include <fetch/Http.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace osubilstm::fetch
{
    struct CatalogBeatmap
    {
        uint32_t Id = 0;
        float Stars = 0.0f;
        float Bpm = 0.0f;
        int Length = 0;
        std::string Version;
    };

    struct CatalogSet
    {
        uint32_t Id = 0;
        uint32_t CreatorId = 0;
        std::string Creator;
        std::string Status;
        std::string Artist;
        std::string Title;
        std::string RankedDate;
        bool DownloadDisabled = false;
        std::vector<CatalogBeatmap> Beatmaps;
    };

    struct ApiCredentials
    {
        std::string ClientId;
        std::string ClientSecret;
    };

    struct SelectionOptions
    {
        size_t TargetSets = 15000;
        int MaxSetsPerMapper = 20;
        int MinimumLengthSeconds = 30;
        int MaximumLengthSeconds = 600;
        uint32_t Seed = 2026;
    };

    using CatalogProgress = std::function<void(const std::string& status, size_t sets)>;

    ApiCredentials LoadCredentials(const std::filesystem::path& environmentFile);
    std::string AccessToken(HttpClient& client, const ApiCredentials& credentials);
    std::vector<CatalogSet> FetchCatalog(const ApiCredentials& credentials, const std::vector<std::string>& statuses, const CatalogProgress& progress);
    void SaveCatalog(const std::vector<CatalogSet>& catalog, const std::filesystem::path& path);
    std::vector<CatalogSet> LoadCatalog(const std::filesystem::path& path);
    std::vector<CatalogSet> SelectBalanced(const std::vector<CatalogSet>& catalog, const SelectionOptions& options);
    std::map<uint32_t, float> StarRatings(const CatalogSet& set);
    std::map<std::string, float> StarsByVersion(const CatalogSet& set);
    int StarBucket(float stars);
}
