#include <pack/PackBuilder.hpp>

#include <cstdlib>
#include <exception>
#include <fetch/Catalog.hpp>
#include <fetch/Mirror.hpp>
#include <format>
#include <iostream>
#include <string_view>

namespace
{
    namespace fs = std::filesystem;
    using namespace osubilstm;

    constexpr std::string_view USAGE = "dataset_build --output <dir> [--sets N] [--shard-size N] [--workers N] [--gpu-engines N] [--statistics-sets N] [--max-per-mapper N] [--seed N] [--credentials file] [--keep-shards]\n";
    constexpr const char* USER_AGENT = "osu-bilstm-dataset/1.0";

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

    std::vector<pack::SetSource> sourcesOf(const std::vector<fetch::CatalogSet>& sets, size_t first, size_t last)
    {
        std::vector<pack::SetSource> sources;

        for(size_t i = first; i < last; ++i)
        {
            const uint32_t id = sets[i].Id;
            sources.push_back({std::to_string(id), [id] {
                                   thread_local fetch::HttpClient client(USER_AGENT);
                                   return fetch::DownloadSet(client, id);
                               },
                               fetch::StarRatings(sets[i]), fetch::StarsByVersion(sets[i])});
        }

        return sources;
    }

    pack::MfccStatistics loadOrEstimateStatistics(const Options& options, const std::vector<fetch::CatalogSet>& selection, pack::MfccEnginePool& pool)
    {
        const fs::path path = options.Output / "stats.json";

        if(fs::exists(path)) return pack::LoadStatisticsJson(path);

        const size_t count = std::min(selection.size(), static_cast<size_t>(options.StatisticsSets));
        const pack::MfccStatistics statistics = pack::EstimateStatistics(sourcesOf(selection, 0, count), options.Workers, pool, progressLine);
        pack::SaveStatisticsJson(statistics, path);
        std::cout << std::format("\n[statistics] from {} sets saved to {}\n", count, path.string());
        return statistics;
    }

    std::vector<fs::path> buildShards(const Options& options, const std::vector<fetch::CatalogSet>& selection, const pack::MfccStatistics& statistics, pack::MfccEnginePool& pool)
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
            const pack::BuildReport report = pack::BuildFromSources(sourcesOf(selection, first, last), directory, statistics, options.Workers, pool, progressLine);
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
        const std::vector<fetch::CatalogSet> selection = loadOrSelect(options, catalog);
        pack::MfccEnginePool pool(options.GpuEngines);
        const pack::MfccStatistics statistics = loadOrEstimateStatistics(options, selection, pool);
        const std::vector<fs::path> shards = buildShards(options, selection, statistics, pool);
        const pack::PackSummary summary = pack::MergePacks(shards, options.Output / "pack", progressLine);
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
