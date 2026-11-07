#include <pack/MusicFeatures.hpp>
#include <pack/PackBuilder.hpp>
#include <pack/PackReader.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace osubilstm::pack
{
    namespace
    {
        constexpr size_t REORDER_WINDOW_PER_WORKER = 4;

        template <typename Work>
        void runWorkers(int workers, size_t count, Work&& work)
        {
            std::atomic<size_t> next{0};
            std::vector<std::jthread> threads;

            for(int worker = 0; worker < workers; ++worker)
            {
                threads.emplace_back([&] {
                    for(size_t index = next++; index < count; index = next++) work(index);
                });
            }
        }

        class OrderedResults
        {
            public:
            explicit OrderedResults(size_t window) : window(window) {}

            void Put(size_t index, std::optional<EncodedSet> result)
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return index < nextIndex + window; });
                ready.emplace(index, std::move(result));
                changed.notify_all();
            }

            std::optional<EncodedSet> Take()
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return ready.contains(nextIndex); });
                std::optional<EncodedSet> result = std::move(ready.at(nextIndex));
                ready.erase(nextIndex++);
                changed.notify_all();
                return result;
            }

            private:
            size_t window;
            size_t nextIndex = 0;
            std::mutex mutex;
            std::condition_variable changed;
            std::map<size_t, std::optional<EncodedSet>> ready;
        };

        std::vector<std::byte> readFile(const std::filesystem::path& path)
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            std::vector<std::byte> bytes(static_cast<size_t>(file.tellg()));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            return bytes;
        }

        LoadedSet loadSource(const SetSource& source, MfccEnginePool& pool)
        {
            return LoadSet(osu::OszArchive(source.Fetch()), source.Name, pool);
        }

        float starRating(const SetSource& source, const osu::Beatmap& map)
        {
            const auto byId = source.StarRatings.find(static_cast<uint32_t>(std::max(map.BeatmapId, 0)));

            if(byId != source.StarRatings.end()) return byId->second;

            const auto byVersion = source.StarsByVersion.find(osu::ToLower(map.Version));
            return byVersion == source.StarsByVersion.end() ? 0.0f : byVersion->second;
        }

        EncodedSet encodeSet(LoadedSet&& loaded, const SetSource& source, const MfccStatistics& statistics, QuantizationTally& tally)
        {
            EncodedSet set;
            set.Name = loaded.Name;
            set.FrameCount = static_cast<uint32_t>(loaded.FrameCount);
            set.Mfcc.resize(loaded.Mfcc.size());
            Quantize(loaded.Mfcc, statistics, set.Mfcc, tally);
            set.Music = ComputeMusicFrames(loaded.Spectral, loaded.Mfcc, statistics);

            for(const LoadedMap& map : loaded.Maps)
            {
                EncodedDiff diff = EncodeDiff(map.Map, loaded.FrameCount);
                diff.Record.StarRating = starRating(source, map.Map);
                const auto votes = source.Tags.find(static_cast<uint32_t>(std::max(map.Map.BeatmapId, 0)));

                if(votes != source.Tags.end()) ApplyTagVotes(diff.Info, votes->second);
                set.Diffs.push_back(std::move(diff));
            }

            return set;
        }

        std::optional<EncodedSet> processSource(const SetSource& source, const MfccStatistics& statistics, MfccEnginePool& pool, QuantizationTally& tally, uint32_t& dropped, std::string& failure)
        {
            try
            {
                LoadedSet loaded = loadSource(source, pool);
                dropped = loaded.DroppedDiffs;
                return encodeSet(std::move(loaded), source, statistics, tally);
            }
            catch(const std::exception& error)
            {
                failure = source.Name + ": " + error.what();
                return std::nullopt;
            }
        }

        EncodedSet readBack(const PackReader& pack, const SetRecord& record, const TagVoteTable& tags)
        {
            EncodedSet set;
            set.Name = pack.String(record.Name);
            set.FrameCount = record.FrameCount;
            const std::span<const int8_t> codes = pack.SetMfcc(record);
            set.Mfcc.assign(codes.begin(), codes.end());
            const std::span<const MusicFrame> music = pack.SetMusic(record);
            set.Music.assign(music.begin(), music.end());

            for(uint32_t d = record.FirstDiff; d < record.FirstDiff + record.DiffCount; ++d)
            {
                const DiffRecord& source = pack.Diffs()[d];
                EncodedDiff diff;
                diff.Record = source;
                diff.Creator = pack.String(source.Creator);
                diff.Version = pack.String(source.Version);
                const auto events = pack.Events().subspan(source.FirstEvent, source.EventCount);
                const auto geometry = pack.Geometry().subspan(source.FirstGeometry, source.GeometryCount);
                const auto timing = pack.Timing().subspan(source.FirstTiming, source.TimingCount);
                diff.Events.assign(events.begin(), events.end());

                if(!pack.Sounds().empty())
                {
                    const auto sounds = pack.Sounds().subspan(source.FirstEvent, source.EventCount);
                    diff.Sounds.assign(sounds.begin(), sounds.end());
                }

                diff.Geometry.assign(geometry.begin(), geometry.end());
                diff.Timing.assign(timing.begin(), timing.end());

                if(!pack.Infos().empty()) diff.Info = pack.Infos()[d];

                const auto votes = tags.find(source.BeatmapId);

                if(votes != tags.end()) ApplyTagVotes(diff.Info, votes->second);

                if(!pack.Paths().empty())
                {
                    const auto paths = pack.Paths().subspan(source.FirstGeometry, source.GeometryCount);
                    diff.Paths.assign(paths.begin(), paths.end());
                }

                set.Diffs.push_back(std::move(diff));
            }

            return set;
        }

        void addTally(const IndexHeader& index, QuantizationTally& tally)
        {
            const double values = static_cast<double>(index.TotalFrames) * config::N_MFCC;
            tally.Values += static_cast<uint64_t>(values);
            tally.Clipped += static_cast<uint64_t>(std::llround(index.ClipFraction * values));
            tally.SquaredError += index.QuantizationRms * index.QuantizationRms * values;
        }
    }

    int WorkerCount(int requested)
    {
        return requested > 0 ? requested : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    }

    std::vector<std::filesystem::path> FindArchives(const BuildOptions& options)
    {
        const std::set<std::string> only(options.OnlySets.begin(), options.OnlySets.end());
        std::map<std::string, std::filesystem::path> unique;

        for(const std::filesystem::path& input : options.Inputs)
        {
            for(const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(input))
            {
                if(entry.path().extension() != ".osz") continue;
                if(!only.empty() && !only.contains(entry.path().stem().string())) continue;

                unique.try_emplace(entry.path().stem().string(), entry.path());
            }
        }

        std::vector<std::filesystem::path> archives;

        for(const auto& [name, path] : unique) archives.push_back(path);

        if(options.Limit > 0 && archives.size() > static_cast<size_t>(options.Limit)) archives.resize(static_cast<size_t>(options.Limit));

        return archives;
    }

    std::vector<SetSource> FileSources(const std::vector<std::filesystem::path>& archives)
    {
        std::vector<SetSource> sources;

        for(const std::filesystem::path& archive : archives) sources.push_back({archive.stem().string(), [archive] { return readFile(archive); }, {}, {}, {}});

        return sources;
    }

    MfccStatistics EstimateStatistics(const std::vector<SetSource>& sample, int workers, MfccEnginePool& pool, const ProgressCallback& progress)
    {
        WelfordAccumulator total;
        std::mutex mutex;
        std::atomic<size_t> done{0};

        runWorkers(workers, sample.size(), [&](size_t index) {
            WelfordAccumulator local;

            try
            {
                local.Add(loadSource(sample[index], pool).Mfcc);
            }
            catch(const std::exception&)
            {
                local = WelfordAccumulator{};
            }

            std::lock_guard lock(mutex);
            total.Merge(local);
            progress(++done, sample.size(), "statistics");
        });

        return total.Finish();
    }

    BuildReport BuildFromSources(const std::vector<SetSource>& sources, const std::filesystem::path& output, const MfccStatistics& statistics, int workers, MfccEnginePool& pool, const ProgressCallback& progress)
    {
        const auto start = std::chrono::steady_clock::now();
        PackWriter writer(output, statistics);
        OrderedResults results(REORDER_WINDOW_PER_WORKER * static_cast<size_t>(workers));
        BuildReport report;
        report.FoundSets = sources.size();
        QuantizationTally tally;
        std::mutex mutex;

        std::jthread producer([&] {
            runWorkers(workers, sources.size(), [&](size_t index) {
                QuantizationTally local;
                uint32_t dropped = 0;
                std::string failure;
                std::optional<EncodedSet> encoded = processSource(sources[index], statistics, pool, local, dropped, failure);
                std::unique_lock lock(mutex);
                tally.Merge(local);
                report.DroppedDiffs += dropped;

                if(!failure.empty()) report.Failures.push_back(std::move(failure));

                lock.unlock();
                results.Put(index, std::move(encoded));
            });
        });

        for(size_t index = 0; index < sources.size(); ++index)
        {
            const std::optional<EncodedSet> set = results.Take();

            if(set && !set->Diffs.empty())
            {
                writer.Append(*set);
                ++report.PackedSets;
            }

            progress(index + 1, sources.size(), "pack");
        }

        producer.join();
        report.Summary = writer.Finish(tally, report.DroppedDiffs);
        report.Seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return report;
    }

    BuildReport BuildPack(const BuildOptions& options, const ProgressCallback& progress)
    {
        const std::vector<SetSource> sources = FileSources(FindArchives(options));
        const int workers = WorkerCount(options.Workers);
        MfccEnginePool pool(options.GpuEngines);
        const size_t sampleSize = std::min(sources.size(), static_cast<size_t>(std::max(options.StatisticsSets, 1)));
        const std::vector<SetSource> sample(sources.begin(), sources.begin() + static_cast<long>(sampleSize));
        const MfccStatistics statistics = options.StatisticsFrom.empty() ? EstimateStatistics(sample, workers, pool, progress) : LoadStatisticsJson(options.StatisticsFrom);
        return BuildFromSources(sources, options.Output, statistics, workers, pool, progress);
    }

    PackSummary MergePacks(const std::vector<std::filesystem::path>& shards, const std::filesystem::path& output, const ProgressCallback& progress, const TagVoteTable& tags)
    {
        if(shards.empty()) throw std::invalid_argument("no shard to merge");

        std::optional<PackWriter> writer;
        QuantizationTally tally;
        uint32_t dropped = 0;

        for(size_t s = 0; s < shards.size(); ++s)
        {
            const PackReader shard(shards[s]);

            if(!writer) writer.emplace(output, shard.Statistics());

            for(const SetRecord& record : shard.Sets()) writer->Append(readBack(shard, record, tags));

            addTally(shard.Index(), tally);
            dropped += shard.Index().DroppedDiffs;
            progress(s + 1, shards.size(), "merge");
        }

        return writer->Finish(tally, dropped);
    }
}
