#include <pack/PackBuilder.hpp>

#include <cstdlib>
#include <exception>
#include <fetch/Catalog.hpp>
#include <fetch/Mirror.hpp>
#include <fetch/Tags.hpp>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <string_view>
#include <thread>

namespace
{
    namespace fs = std::filesystem;
    using namespace osubilstm;

    constexpr std::string_view USAGE = "dataset_build --output <dir> [--sets N] [--shard-size N] [--workers N] [--gpu-engines N] [--statistics-sets N] [--max-per-mapper N] [--seed N] [--credentials file] [--keep-shards] [--no-tags] [--extra-tagged N]\n";
    constexpr const char* USER_AGENT = "osu-bilstm-dataset/1.0";
    constexpr size_t TAG_REPORT_INTERVAL = 250;

    struct Options
    {
        fs::path Output;
        fs::path Credentials = fs::path(std::getenv("HOME") ? std::getenv("HOME") : ".") / ".config/osu-bilstm/osu_api.env";
        fetch::SelectionOptions Selection;
        size_t ShardSize = 512;
        int Workers = 8;
        int GpuEngines = 2;
        int StatisticsSets = 256;
        bool KeepShards = false;
        bool Tags = true;
        size_t ExtraTagged = std::numeric_limits<size_t>::max();
    };

    bool parseArguments(int argc, char** argv, Options& options)
    {
        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];
            const bool hasValue = i + 1 < argc;

            if(argument == "--output" && hasValue) options.Output = argv[++i];
            else if(argument == "--sets" && hasValue) options.Selection.TargetSets = std::stoul(argv[++i]);
            else if(argument == "--shard-size" && hasValue) options.ShardSize = std::stoul(argv[++i]);
            else if(argument == "--workers" && hasValue) options.Workers = std::stoi(argv[++i]);
            else if(argument == "--gpu-engines" && hasValue) options.GpuEngines = std::stoi(argv[++i]);
            else if(argument == "--statistics-sets" && hasValue) options.StatisticsSets = std::stoi(argv[++i]);
            else if(argument == "--max-per-mapper" && hasValue) options.Selection.MaxSetsPerMapper = std::stoi(argv[++i]);
            else if(argument == "--seed" && hasValue) options.Selection.Seed = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if(argument == "--credentials" && hasValue) options.Credentials = argv[++i];
            else if(argument == "--keep-shards") options.KeepShards = true;
            else if(argument == "--no-tags") options.Tags = false;
            else if(argument == "--extra-tagged" && hasValue) options.ExtraTagged = std::stoul(argv[++i]);
            else return false;
        }

        return !options.Output.empty() && options.ShardSize > 0;
    }

    void progressLine(size_t done, size_t total, const std::string& stage)
    {
        std::cout << std::format("\r[{}] {}/{}      ", stage, done, total) << std::flush;
    }

    std::vector<fetch::CatalogSet> loadOrFetchCatalog(const Options& options)
    {
        const fs::path path = options.Output / "catalog.jsonl";

        if(fs::exists(path)) return fetch::LoadCatalog(path);

        std::cout << "[catalog] querying the osu! API (ranked + loved osu!standard)\n";
        const auto progress = [](const std::string& status, size_t sets) {
            std::cout << std::format("\r[catalog] {} : {} sets      ", status, sets) << std::flush;
        };
        std::vector<fetch::CatalogSet> catalog = fetch::FetchCatalog(fetch::LoadCredentials(options.Credentials), {"ranked", "loved"}, progress);
        fetch::SaveCatalog(catalog, path);
        std::cout << std::format("\n[catalog] {} sets saved to {}\n", catalog.size(), path.string());
        return catalog;
    }

    std::vector<fetch::CatalogSet> loadOrSelect(const Options& options, const std::vector<fetch::CatalogSet>& catalog)
    {
        const fs::path path = options.Output / "selection.jsonl";

        if(fs::exists(path)) return fetch::LoadCatalog(path);

        std::vector<fetch::CatalogSet> selection = fetch::SelectBalanced(catalog, options.Selection);
        fetch::SaveCatalog(selection, path);
        std::vector<size_t> buckets(9, 0);

        for(const fetch::CatalogSet& set : selection)
        {
            for(const fetch::CatalogBeatmap& beatmap : set.Beatmaps) ++buckets[fetch::StarBucket(beatmap.Stars)];
        }

        std::cout << std::format("[select] {} sets; difficulties per star bucket (<2, 2, 3, ... 9+):", selection.size());

        for(size_t count : buckets) std::cout << ' ' << count;

        std::cout << '\n';
        return selection;
    }

    void tagProgress(const std::string& status, size_t done, size_t total)
    {
        if(done % TAG_REPORT_INTERVAL == 0 || done == total) std::cout << std::format("\n[tags] {} {}/{}", status, done, total) << std::flush;
    }

    std::map<uint32_t, int> loadOrSearchTagged(const Options& options, fetch::ApiSession& session)
    {
        const fs::path path = options.Output / "tagged_sets.json";

        if(fs::exists(path))
        {
            std::ifstream file(path);
            std::map<uint32_t, int> hits;

            for(const auto& [id, count] : nlohmann::json::parse(file).items()) hits[static_cast<uint32_t>(std::stoul(id))] = count.get<int>();

            return hits;
        }

        const std::map<uint32_t, int> hits = fetch::SetsWithTags(session, fetch::WantedTagNames(), {"ranked", "loved"}, tagProgress);
        nlohmann::json json = nlohmann::json::object();

        for(const auto& [id, count] : hits) json[std::to_string(id)] = count;

        std::ofstream(path) << json.dump();
        std::cout << std::format("\n[tags] {} ranked/loved sets carry at least one wanted tag\n", hits.size());
        return hits;
    }

    std::vector<fetch::CatalogSet> withTaggedExtras(const Options& options, const std::vector<fetch::CatalogSet>& catalog, std::vector<fetch::CatalogSet> selection, const std::map<uint32_t, int>& tagged)
    {
        const fs::path path = options.Output / "selection_tagged.jsonl";

        if(fs::exists(path)) return fetch::LoadCatalog(path);

        std::set<uint32_t> chosen;

        for(const fetch::CatalogSet& set : selection) chosen.insert(set.Id);

        std::vector<const fetch::CatalogSet*> extras;

        for(const fetch::CatalogSet& set : catalog)
        {
            if(!chosen.contains(set.Id) && tagged.contains(set.Id) && !set.DownloadDisabled && !set.Beatmaps.empty()) extras.push_back(&set);
        }

        std::ranges::stable_sort(extras, [&](const fetch::CatalogSet* a, const fetch::CatalogSet* b) { return tagged.at(a->Id) > tagged.at(b->Id); });
        extras.resize(std::min(extras.size(), options.ExtraTagged));

        for(const fetch::CatalogSet* set : extras) selection.push_back(*set);

        fetch::SaveCatalog(selection, path);
        std::cout << std::format("[select] {} extra tagged sets added ({} sets in total)\n", extras.size(), selection.size());
        return selection;
    }

    std::map<uint32_t, std::vector<pack::TagVote>> fetchTags(const Options& options, fetch::ApiSession& session, const std::vector<fetch::CatalogSet>& selection, const std::map<uint32_t, int>& tagged)
    {
        std::vector<uint32_t> ids;

        for(const fetch::CatalogSet& set : selection)
        {
            if(tagged.contains(set.Id)) ids.push_back(set.Id);
        }

        const fetch::TagTable table = fetch::FetchBeatmapTags(session, ids, options.Output / "tags.jsonl", tagProgress);
        std::map<uint32_t, std::vector<pack::TagVote>> votes;

        for(const auto& [beatmap, list] : table)
        {
            for(const auto& [tag, count] : list) votes[beatmap].push_back({tag, count});
        }

        std::cout << std::format("\n[tags] {} difficulties carry user tags\n", votes.size());
        return votes;
    }

    std::vector<pack::SetSource> sourcesOf(const std::vector<fetch::CatalogSet>& sets, size_t first, size_t last, const std::map<uint32_t, std::vector<pack::TagVote>>& tags)
    {
        std::vector<pack::SetSource> sources;

        for(size_t i = first; i < last; ++i)
        {
            const uint32_t id = sets[i].Id;
            sources.push_back({std::to_string(id), [id] {
                                   thread_local fetch::HttpClient client(USER_AGENT);
                                   return fetch::DownloadSet(client, id);
                               },
                               fetch::StarRatings(sets[i]),
                               fetch::StarsByVersion(sets[i]),
                               {}});

            for(const fetch::CatalogBeatmap& beatmap : sets[i].Beatmaps)
            {
                const auto found = tags.find(beatmap.Id);

                if(found != tags.end()) sources.back().Tags[beatmap.Id] = found->second;
            }
        }

        return sources;
    }

    pack::MfccStatistics loadOrEstimateStatistics(const Options& options, const std::vector<fetch::CatalogSet>& selection, pack::MfccEnginePool& pool)
    {
        const fs::path path = options.Output / "stats.json";

        if(fs::exists(path)) return pack::LoadStatisticsJson(path);

        const size_t count = std::min(selection.size(), static_cast<size_t>(options.StatisticsSets));
        const pack::MfccStatistics statistics = pack::EstimateStatistics(sourcesOf(selection, 0, count, {}), options.Workers, pool, progressLine);
        pack::SaveStatisticsJson(statistics, path);
        std::cout << std::format("\n[statistics] from {} sets saved to {}\n", count, path.string());
        return statistics;
    }

    std::vector<fs::path> buildShards(const Options& options, const std::vector<fetch::CatalogSet>& selection, const std::map<uint32_t, std::vector<pack::TagVote>>& tags, const pack::MfccStatistics& statistics, pack::MfccEnginePool& pool)
    {
        std::vector<fs::path> shards;
        const size_t count = (selection.size() + options.ShardSize - 1) / options.ShardSize;

        for(size_t shard = 0; shard < count; ++shard)
        {
            const fs::path directory = options.Output / "shards" / std::format("{:04}", shard);
            shards.push_back(directory);

            if(fs::exists(pack::PackWriter::IndexPath(directory))) continue;

            const size_t first = shard * options.ShardSize;
            const size_t last = std::min(selection.size(), first + options.ShardSize);
            const pack::BuildReport report = pack::BuildFromSources(sourcesOf(selection, first, last, tags), directory, statistics, options.Workers, pool, progressLine);
            std::cout << std::format("\n[shard {}/{}] {} sets packed, {} failed, {:.2f} GB, {:.0f} s\n", shard + 1, count, report.PackedSets, report.Failures.size(), report.Summary.PackBytes / 1e9, report.Seconds);

            for(const std::string& failure : report.Failures) std::cout << "  failed: " << failure << '\n';
        }

        return shards;
    }
}

int main(int argc, char** argv)
{
    Options options;

    if(!parseArguments(argc, argv, options))
    {
        std::cerr << USAGE;
        return 1;
    }

    try
    {
        fs::create_directories(options.Output);
        const std::vector<fetch::CatalogSet> catalog = loadOrFetchCatalog(options);
        std::vector<fetch::CatalogSet> selection = loadOrSelect(options, catalog);
        pack::TagVoteTable tags;
        std::map<uint32_t, int> tagged;
        std::exception_ptr tagFailure;
        std::jthread tagFetcher;

        if(options.Tags)
        {
            fetch::ApiSession session(fetch::LoadCredentials(options.Credentials), USER_AGENT);
            tagged = loadOrSearchTagged(options, session);
            selection = withTaggedExtras(options, catalog, selection, tagged);
            tagFetcher = std::jthread([&] {
                try
                {
                    fetch::ApiSession worker(fetch::LoadCredentials(options.Credentials), USER_AGENT);
                    tags = fetchTags(options, worker, selection, tagged);
                }
                catch(...)
                {
                    tagFailure = std::current_exception();
                } });
        }

        pack::MfccEnginePool pool(options.GpuEngines);
        const pack::MfccStatistics statistics = loadOrEstimateStatistics(options, selection, pool);
        const std::vector<fs::path> shards = buildShards(options, selection, {}, statistics, pool);

        if(tagFetcher.joinable()) tagFetcher.join();
        if(tagFailure) std::rethrow_exception(tagFailure);

        const pack::PackSummary summary = pack::MergePacks(shards, options.Output / "pack", progressLine, tags);
        std::cout << std::format("\n[pack] {} sets, {} diffs, {} frames, {:.2f} GB at {}\n", summary.Index.SetCount, summary.Index.DiffCount, summary.Index.TotalFrames, summary.PackBytes / 1e9, (options.Output / "pack").string());

        if(!options.KeepShards) fs::remove_all(options.Output / "shards");

        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << "\ndataset_build failed: " << error.what() << '\n';
        return 1;
    }
}
