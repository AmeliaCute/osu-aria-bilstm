#pragma once

#include <cstdint>
#include <fetch/Catalog.hpp>
#include <fetch/Http.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace osubilstm::fetch
{
    struct TagDefinition
    {
        int Id = 0;
        std::string Name;
    };

    using TagVotes = std::vector<std::pair<int, int>>;
    using TagTable = std::map<uint32_t, TagVotes>;
    using TagProgress = std::function<void(const std::string& status, size_t done, size_t total)>;

    class ApiSession
    {
        public:
        ApiSession(const ApiCredentials& credentials, const std::string& userAgent);

        std::string Get(const std::string& path);

        private:
        HttpClient client;
        std::string token;
    };

    std::vector<TagDefinition> FetchTagDefinitions(ApiSession& session);
    std::vector<std::string> WantedTagNames();
    std::map<uint32_t, int> SetsWithTags(ApiSession& session, const std::vector<std::string>& tagNames, const std::vector<std::string>& statuses, const TagProgress& progress);
    TagTable FetchBeatmapTags(ApiSession& session, const std::vector<uint32_t>& setIds, const std::filesystem::path& cache, const TagProgress& progress);
    TagTable LoadTagTable(const std::filesystem::path& cache);
    TagTable ParseSetTags(const std::string& body);
}
