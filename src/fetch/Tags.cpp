#include <chrono>
#include <fetch/Tags.hpp>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>

namespace osubilstm::fetch
{
    namespace
    {
        constexpr const char* OSU_BASE = "https://osu.ppy.sh";
        constexpr std::chrono::milliseconds API_INTERVAL{1000};
        constexpr char QUOTE = '"';
        constexpr const char* WANTED_TAGS[] = {"skillset/tech", "tech/slider tech", "tech/finger control", "tech/aim control", "sliders/complex sv", "sliders/complex slidershapes", "sliders/low sv", "sliders/high sv", "skillset/jumps", "jumps/sharp", "jumps/wide", "jumps/cross-screen", "skillset/streams", "streams/flow aim", "streams/bursts", "streams/spaced streams", "skillset/alt", "skillset/reading", "reading/overlaps", "style/geometric", "style/symmetrical", "style/clean", "style/freeform", "expression/progression"};

        std::vector<std::string> headers(const std::string& token)
        {
            return {"Accept: application/json", "Authorization: Bearer " + token};
        }

        std::set<uint32_t> cachedSets(const std::filesystem::path& cache)
        {
            std::set<uint32_t> sets;
            std::ifstream file(cache);

            for(std::string line; std::getline(file, line);)
            {
                if(!line.empty()) sets.insert(nlohmann::json::parse(line).at("set").get<uint32_t>());
            }

            return sets;
        }

        void readTagTable(const std::filesystem::path& cache, TagTable& table)
        {
            std::ifstream file(cache);

            for(std::string line; std::getline(file, line);)
            {
                if(line.empty()) continue;

                for(const auto& [beatmap, votes] : nlohmann::json::parse(line).at("beatmaps").items()) table[static_cast<uint32_t>(std::stoul(beatmap))] = votes.get<TagVotes>();
            }
        }
    }

    ApiSession::ApiSession(const ApiCredentials& credentials, const std::string& userAgent) : client(userAgent), token(AccessToken(client, credentials)) {}

    std::string ApiSession::Get(const std::string& path)
    {
        const std::optional<std::string> body = client.Get(std::string(OSU_BASE) + path, headers(token), RetryPolicy{});
        std::this_thread::sleep_for(API_INTERVAL);

        if(!body) throw std::runtime_error("osu! API request failed: " + path);

        return *body;
    }

    std::vector<TagDefinition> FetchTagDefinitions(ApiSession& session)
    {
        const nlohmann::json json = nlohmann::json::parse(session.Get("/api/v2/tags"));
        std::vector<TagDefinition> tags;

        for(const nlohmann::json& tag : json.value("tags", nlohmann::json::array())) tags.push_back({tag.value("id", 0), tag.value("name", std::string())});

        return tags;
    }

    std::vector<std::string> WantedTagNames()
    {
        return {std::begin(WANTED_TAGS), std::end(WANTED_TAGS)};
    }

    std::map<uint32_t, int> SetsWithTags(ApiSession& session, const std::vector<std::string>& tagNames, const std::vector<std::string>& statuses, const TagProgress& progress)
    {
        std::map<uint32_t, int> hits;

        for(size_t t = 0; t < tagNames.size(); ++t)
        {
            for(const std::string& status : statuses)
            {
                std::string cursor;

                do
                {
                    std::string path = "/api/v2/beatmapsets/search?m=0&nsfw=true&s=" + status + "&q=" + HttpClient::Escape(std::string("tag=") + QUOTE + tagNames[t] + QUOTE);

                    if(!cursor.empty()) path += "&cursor_string=" + HttpClient::Escape(cursor);

                    const nlohmann::json page = nlohmann::json::parse(session.Get(path));
                    const nlohmann::json sets = page.value("beatmapsets", nlohmann::json::array());

                    for(const nlohmann::json& set : sets) ++hits[set.value("id", 0u)];

                    cursor = sets.empty() || !page.contains("cursor_string") || !page["cursor_string"].is_string() ? std::string() : page["cursor_string"].get<std::string>();
                } while(!cursor.empty());

                progress(tagNames[t] + " " + status, t + 1, tagNames.size());
            }
        }

        return hits;
    }

    TagTable ParseSetTags(const std::string& body)
    {
        const nlohmann::json set = nlohmann::json::parse(body);
        TagTable table;

        for(const nlohmann::json& beatmap : set.value("beatmaps", nlohmann::json::array()))
        {
            TagVotes votes;

            if(beatmap.contains("top_tag_ids") && beatmap["top_tag_ids"].is_array())
            {
                for(const nlohmann::json& vote : beatmap["top_tag_ids"]) votes.emplace_back(vote.value("tag_id", 0), vote.value("count", 0));
            }

            if(!votes.empty()) table[beatmap.value("id", 0u)] = votes;
        }

        return table;
    }

    TagTable FetchBeatmapTags(ApiSession& session, const std::vector<uint32_t>& setIds, const std::filesystem::path& cache, const TagProgress& progress)
    {
        const std::set<uint32_t> done = cachedSets(cache);
        std::ofstream output(cache, std::ios::app);
        size_t finished = 0;

        for(uint32_t id : setIds)
        {
            ++finished;

            if(done.contains(id)) continue;

            const TagTable tags = ParseSetTags(session.Get("/api/v2/beatmapsets/" + std::to_string(id)));
            nlohmann::json line{{"set", id}, {"beatmaps", nlohmann::json::object()}};

            for(const auto& [beatmap, votes] : tags) line["beatmaps"][std::to_string(beatmap)] = votes;

            output << line.dump() << '\n'
                   << std::flush;
            progress("set tags", finished, setIds.size());
        }

        return LoadTagTable(cache);
    }

    TagTable LoadTagTable(const std::filesystem::path& cache)
    {
        TagTable table;
        readTagTable(cache, table);
        return table;
    }
}
