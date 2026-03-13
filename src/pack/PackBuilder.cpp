#include <pack/PackBuilder.hpp>
#include <pack/SetLoader.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace osubilstm::pack
{
    namespace
    {
        constexpr size_t REORDER_WINDOW_PER_WORKER = 4;

        int workerCount(const BuildOptions& options)
        {
            return options.Workers > 0 ? options.Workers : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        }

        template <typename Work>
        void runWorkers(int workers, size_t count, Work&& work)
        {
            std::atomic<size_t> next{0};
            std::vector<std::jthread> threads;

            for(int worker = 0; worker < workers; ++worker)
            {
                threads.emplace_back([&]
                                     {
                    for(size_t index = next++; index < count; index = next++) work(index); });
            }
        }

        class OrderedResults
        {
            public:
            explicit OrderedResults(size_t window) : window(window) {}

            void Put(size_t index, std::optional<EncodedSet> result)
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&]
                             { return index < nextIndex + window; });
                ready.emplace(index, std::move(result));
                changed.notify_all();
            }

            std::optional<EncodedSet> Take()
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&]
                             { return ready.contains(nextIndex); });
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

        std::vector<std::filesystem::path> sampleArchives(const std::vector<std::filesystem::path>& archives, int limit)
        {
            if(limit <= 0 || archives.size() <= static_cast<size_t>(limit)) return archives;

            std::vector<std::filesystem::path> sample;
            const size_t step = archives.size() / static_cast<size_t>(limit);

            for(size_t i = 0; i < archives.size() && sample.size() < static_cast<size_t>(limit); i += step) sample.push_back(archives[i]);

            return sample;
        }

        std::optional<LoadedSet> tryLoad(const std::filesystem::path& archive, MfccEnginePool& pool)
        {
            try
            {
                return LoadSet(archive, pool);
            }
            catch(const std::exception&)
            {
                return std::nullopt;
            }
        }

        MfccStatistics estimateStatistics(const std::vector<std::filesystem::path>& archives, const BuildOptions& options, MfccEnginePool& pool, const ProgressCallback& progress)
        {
            if(!options.StatisticsFrom.empty()) return LoadStatisticsJson(options.StatisticsFrom);

            const std::vector<std::filesystem::path> sample = sampleArchives(archives, options.StatisticsSets);
            WelfordAccumulator total;
            std::mutex mutex;
            std::atomic<size_t> done{0};

            runWorkers(workerCount(options), sample.size(), [&](size_t index)
                       {
                WelfordAccumulator local;
                const std::optional<LoadedSet> loaded = tryLoad(sample[index], pool);

                if(loaded) local.Add(loaded->Mfcc);

                std::lock_guard lock(mutex);
                total.Merge(local);
                progress(++done, sample.size(), "statistics"); });

            return total.Finish();
        }

        EncodedSet encodeSet(LoadedSet&& loaded, const MfccStatistics& statistics, QuantizationTally& tally)
        {
            EncodedSet set;
            set.Name = loaded.Name;
            set.FrameCount = static_cast<uint32_t>(loaded.FrameCount);
            set.Mfcc.resize(loaded.Mfcc.size());
            Quantize(loaded.Mfcc, statistics, set.Mfcc, tally);

            for(const LoadedMap& map : loaded.Maps) set.Diffs.push_back(EncodeDiff(map.Map, loaded.FrameCount));

            return set;
        }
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

    BuildReport BuildPack(const BuildOptions& options, const ProgressCallback& progress)
    {
        const auto start = std::chrono::steady_clock::now();
        const std::vector<std::filesystem::path> archives = FindArchives(options);
        const int workers = workerCount(options);
        MfccEnginePool pool(options.GpuEngines);
        const MfccStatistics statistics = estimateStatistics(archives, options, pool, progress);
        PackWriter writer(options.Output, statistics);
        OrderedResults results(REORDER_WINDOW_PER_WORKER * static_cast<size_t>(workers));
        BuildReport report;
        report.FoundSets = archives.size();
        QuantizationTally tally;
        std::mutex mutex;

        std::jthread producer([&]
                              { runWorkers(workers, archives.size(), [&](size_t index)
                                           {
                std::optional<EncodedSet> encoded;
                QuantizationTally local;
                uint32_t dropped = 0;
                std::string failure;

                try
                {
                    LoadedSet loaded = LoadSet(archives[index], pool);
                    dropped = loaded.DroppedDiffs;
                    encoded = encodeSet(std::move(loaded), statistics, local);
                }
                catch(const std::exception& error)
                {
                    failure = archives[index].filename().string() + ": " + error.what();
                }

                std::unique_lock lock(mutex);
                tally.Merge(local);
                report.DroppedDiffs += dropped;

                if(!failure.empty()) report.Failures.push_back(std::move(failure));

                lock.unlock();
                results.Put(index, std::move(encoded)); }); });

        for(size_t index = 0; index < archives.size(); ++index)
        {
            const std::optional<EncodedSet> set = results.Take();

            if(set && !set->Diffs.empty())
            {
                writer.Append(*set);
                ++report.PackedSets;
            }

            progress(index + 1, archives.size(), "pack");
        }

        producer.join();
        report.Summary = writer.Finish(tally, report.DroppedDiffs);
        report.Seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return report;
    }
}
