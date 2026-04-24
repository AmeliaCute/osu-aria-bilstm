#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fetch/Catalog.hpp>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace osubilstm::fetch
{
    namespace
    {
        constexpr const char* OSU_BASE = "https://osu.ppy.sh";
        constexpr const char* USER_AGENT = "osu-bilstm-dataset/1.0";
        constexpr int FIRST_RANKED_YEAR = 2007;
        constexpr int LAST_RANKED_YEAR = 2030;
        constexpr int STAR_BUCKETS = 9;
        constexpr std::chrono::milliseconds API_INTERVAL{1000};

        std::string stringOr(const nlohmann::json& json, const char* key)
        {
            const auto found = json.find(key);
            return found != json.end() && found->is_string() ? found->get<std::string>() : std::string();
        }

        std::string accessToken(HttpClient& client, const ApiCredentials& credentials)
        {
            const std::string form = "client_id=" + HttpClient::Escape(credentials.ClientId) + "&client_secret=" + HttpClient::Escape(credentials.ClientSecret) + "&grant_type=client_credentials&scope=public";
            const std::optional<std::string> body = client.Post(std::string(OSU_BASE) + "/oauth/token", form, {"Accept: application/json", "Content-Type: application/x-www-form-urlencoded"}, RetryPolicy{});

            if(!body) throw std::runtime_error("osu! API login failed: check OSU_CLIENT_ID / OSU_CLIENT_SECRET");

            return nlohmann::json::parse(*body).at("access_token").get<std::string>();
        }

        CatalogSet parseSet(const nlohmann::json& json)
        {
            CatalogSet set;
            set.Id = json.value("id", 0u);
            set.CreatorId = json.value("user_id", 0u);
            set.Creator = stringOr(json, "creator");
            set.Status = stringOr(json, "status");
            set.Artist = stringOr(json, "artist");
            set.Title = stringOr(json, "title");
            set.RankedDate = stringOr(json, "ranked_date");

            if(json.contains("availability") && json["availability"].is_object()) set.DownloadDisabled = json["availability"].value("download_disabled", false);

            for(const nlohmann::json& beatmap : json.value("beatmaps", nlohmann::json::array()))
            {
                if(beatmap.value("mode_int", -1) != 0 || beatmap.value("convert", false)) continue;

                set.Beatmaps.push_back({beatmap.value("id", 0u), beatmap.value("difficulty_rating", 0.0f), beatmap.value("bpm", 0.0f), beatmap.value("hit_length", 0), stringOr(beatmap, "version")});
            }

            return set;
        }

        void fetchQuery(HttpClient& client, const std::string& token, const std::string& status, const std::string& query, std::vector<CatalogSet>& catalog, const CatalogProgress& progress)
        {
            std::string cursor;

            while(true)
            {
                std::string url = std::string(OSU_BASE) + "/api/v2/beatmapsets/search?m=0&nsfw=true&s=" + status;

                if(!query.empty()) url += "&q=" + HttpClient::Escape(query);
                if(!cursor.empty()) url += "&cursor_string=" + HttpClient::Escape(cursor);

                const std::optional<std::string> body = client.Get(url, {"Accept: application/json", "Authorization: Bearer " + token}, RetryPolicy{});
                std::this_thread::sleep_for(API_INTERVAL);

                if(!body) throw std::runtime_error("osu! API search failed for " + status + " " + query);

                const nlohmann::json page = nlohmann::json::parse(*body);

                for(const nlohmann::json& set : page.value("beatmapsets", nlohmann::json::array())) catalog.push_back(parseSet(set));

                progress(status + (query.empty() ? "" : " " + query), catalog.size());
                cursor = stringOr(page, "cursor_string");

                if(cursor.empty() || page.value("beatmapsets", nlohmann::json::array()).empty()) return;
            }
        }

        void removeDuplicates(std::vector<CatalogSet>& catalog)
        {
            std::ranges::sort(catalog, {}, &CatalogSet::Id);
            const auto [first, last] = std::ranges::unique(catalog, {}, &CatalogSet::Id);
            catalog.erase(first, last);
        }

        bool eligible(const CatalogSet& set, const SelectionOptions& options)
        {
            if(set.DownloadDisabled || set.Beatmaps.empty()) return false;

            return std::ranges::any_of(set.Beatmaps, [&](const CatalogBeatmap& beatmap) { return beatmap.Length >= options.MinimumLengthSeconds && beatmap.Length <= options.MaximumLengthSeconds; });
        }
    }

    ApiCredentials LoadCredentials(const std::filesystem::path& environmentFile)
    {
        ApiCredentials credentials;
        std::ifstream file(environmentFile);

        for(std::string line; std::getline(file, line);)
        {
            const size_t equals = line.find('=');

            if(equals == std::string::npos) continue;

            const std::string key = line.substr(0, equals);
            const std::string value = line.substr(equals + 1);

            if(key == "OSU_CLIENT_ID") credentials.ClientId = value;
            else if(key == "OSU_CLIENT_SECRET") credentials.ClientSecret = value;
        }

        if(const char* id = std::getenv("OSU_CLIENT_ID")) credentials.ClientId = id;
        if(const char* secret = std::getenv("OSU_CLIENT_SECRET")) credentials.ClientSecret = secret;

        if(credentials.ClientId.empty() || credentials.ClientSecret.empty()) throw std::runtime_error("osu! API credentials missing (" + environmentFile.string() + " or OSU_CLIENT_ID / OSU_CLIENT_SECRET)");

        return credentials;
    }

    std::vector<CatalogSet> FetchCatalog(const ApiCredentials& credentials, const std::vector<std::string>& statuses, const CatalogProgress& progress)
    {
        HttpClient client(USER_AGENT);
        const std::string token = accessToken(client, credentials);
        std::vector<CatalogSet> catalog;

        for(const std::string& status : statuses)
        {
            if(status != "ranked")
            {
                fetchQuery(client, token, status, "", catalog, progress);
                continue;
            }

            for(int year = FIRST_RANKED_YEAR; year <= LAST_RANKED_YEAR; ++year) fetchQuery(client, token, status, "ranked=" + std::to_string(year), catalog, progress);
        }

        removeDuplicates(catalog);
        return catalog;
    }

    void SaveCatalog(const std::vector<CatalogSet>& catalog, const std::filesystem::path& path)
    {
        const std::filesystem::path temporary = path.string() + ".tmp";
        std::ofstream file(temporary, std::ios::trunc);

        for(const CatalogSet& set : catalog)
        {
            nlohmann::json beatmaps = nlohmann::json::array();

            for(const CatalogBeatmap& beatmap : set.Beatmaps) beatmaps.push_back({{"id", beatmap.Id}, {"stars", beatmap.Stars}, {"bpm", beatmap.Bpm}, {"length", beatmap.Length}, {"version", beatmap.Version}});

            const nlohmann::json line = {{"id", set.Id}, {"creator_id", set.CreatorId}, {"creator", set.Creator}, {"status", set.Status}, {"artist", set.Artist}, {"title", set.Title}, {"ranked_date", set.RankedDate}, {"download_disabled", set.DownloadDisabled}, {"beatmaps", beatmaps}};
            file << line.dump() << '\n';
        }

        file.close();
        std::filesystem::rename(temporary, path);
    }

    std::vector<CatalogSet> LoadCatalog(const std::filesystem::path& path)
    {
        std::ifstream file(path);
        std::vector<CatalogSet> catalog;

        if(!file) throw std::runtime_error("cannot open " + path.string());

        for(std::string line; std::getline(file, line);)
        {
            const nlohmann::json json = nlohmann::json::parse(line);
            CatalogSet set;
            set.Id = json.at("id").get<uint32_t>();
            set.CreatorId = json.value("creator_id", 0u);
            set.Creator = stringOr(json, "creator");
            set.Status = stringOr(json, "status");
            set.Artist = stringOr(json, "artist");
            set.Title = stringOr(json, "title");
            set.RankedDate = stringOr(json, "ranked_date");
            set.DownloadDisabled = json.value("download_disabled", false);

            for(const nlohmann::json& beatmap : json.at("beatmaps")) set.Beatmaps.push_back({beatmap.at("id").get<uint32_t>(), beatmap.value("stars", 0.0f), beatmap.value("bpm", 0.0f), beatmap.value("length", 0), stringOr(beatmap, "version")});

            catalog.push_back(std::move(set));
        }

        return catalog;
    }

    int StarBucket(float stars)
    {
        return std::clamp(static_cast<int>(std::floor(stars)) - 1, 0, STAR_BUCKETS - 1);
    }

    std::vector<CatalogSet> SelectBalanced(const std::vector<CatalogSet>& catalog, const SelectionOptions& options)
    {
        std::vector<const CatalogSet*> candidates;
        size_t diffCount = 0;

        for(const CatalogSet& set : catalog)
        {
            if(!eligible(set, options)) continue;

            candidates.push_back(&set);
            diffCount += set.Beatmaps.size();
        }

        std::mt19937 random(options.Seed);
        std::ranges::shuffle(candidates, random);
        const double averageDiffs = candidates.empty() ? 1.0 : static_cast<double>(diffCount) / static_cast<double>(candidates.size());
        const double bucketTarget = static_cast<double>(options.TargetSets) * averageDiffs / STAR_BUCKETS;
        std::vector<double> buckets(STAR_BUCKETS, 0.0);
        std::unordered_map<uint32_t, int> perMapper;
        std::vector<CatalogSet> selected;

        for(const CatalogSet* set : candidates)
        {
            if(selected.size() >= options.TargetSets) break;
            if(perMapper[set->CreatorId] >= options.MaxSetsPerMapper) continue;

            const bool needed = std::ranges::any_of(set->Beatmaps, [&](const CatalogBeatmap& beatmap) { return buckets[StarBucket(beatmap.Stars)] < bucketTarget; });

            if(!needed) continue;

            for(const CatalogBeatmap& beatmap : set->Beatmaps) buckets[StarBucket(beatmap.Stars)] += 1.0;

            ++perMapper[set->CreatorId];
            selected.push_back(*set);
        }

        return selected;
    }

    std::map<uint32_t, float> StarRatings(const CatalogSet& set)
    {
        std::map<uint32_t, float> ratings;

        for(const CatalogBeatmap& beatmap : set.Beatmaps) ratings[beatmap.Id] = beatmap.Stars;

        return ratings;
    }

    std::map<std::string, float> StarsByVersion(const CatalogSet& set)
    {
        std::map<std::string, float> ratings;

        for(const CatalogBeatmap& beatmap : set.Beatmaps)
        {
            std::string version = beatmap.Version;
            std::ranges::transform(version, version.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            ratings[version] = beatmap.Stars;
        }

        return ratings;
    }
}
