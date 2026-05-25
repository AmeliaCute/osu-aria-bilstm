#include <audio/AudioDecoder.hpp>
#include <core/Config.hpp>
#include <osu/OszArchive.hpp>
#include <pack/SetLoader.hpp>

#include <algorithm>
#include <stdexcept>

namespace osubilstm::pack
{
    namespace
    {
        bool isAudioName(std::string_view lowerName)
        {
            return lowerName.ends_with(".mp3") || lowerName.ends_with(".ogg") || lowerName.ends_with(".wav");
        }

        const osu::ArchiveEntry* largestAudio(const osu::OszArchive& archive)
        {
            const osu::ArchiveEntry* best = nullptr;

            for(const osu::ArchiveEntry& entry : archive.Entries())
            {
                if(!isAudioName(entry.LowerName)) continue;
                if(best && entry.UncompressedSize <= best->UncompressedSize) continue;

                best = &entry;
            }

            return best;
        }

        std::vector<LoadedMap> readStandardMaps(const osu::OszArchive& archive)
        {
            std::vector<const osu::ArchiveEntry*> entries;

            for(const osu::ArchiveEntry& entry : archive.Entries())
            {
                if(entry.LowerName.ends_with(".osu")) entries.push_back(&entry);
            }

            std::ranges::sort(entries, {}, &osu::ArchiveEntry::LowerName);
            std::vector<LoadedMap> maps;

            for(const osu::ArchiveEntry* entry : entries)
            {
                osu::Beatmap map = osu::ParseBeatmap(archive.ReadText(*entry));

                if(map.Mode != 0) continue;

                maps.push_back({entry->Name, std::move(map)});
            }

            return maps;
        }

        uint32_t keepMapsUsing(std::vector<LoadedMap>& maps, const std::string& lowerAudio)
        {
            const size_t before = maps.size();
            std::erase_if(maps, [&](const LoadedMap& map) { return osu::ToLower(map.Map.AudioFilename) != lowerAudio; });
            return static_cast<uint32_t>(before - maps.size());
        }
    }

    MfccEnginePool::MfccEnginePool(int engineCount)
    {
        for(int i = 0; i < engineCount; ++i) idle.push_back(std::make_unique<kernels::MfccEngine>());
    }

    std::unique_ptr<kernels::MfccEngine> MfccEnginePool::acquire()
    {
        std::unique_lock lock(mutex);
        available.wait(lock, [&] { return !idle.empty(); });
        std::unique_ptr<kernels::MfccEngine> engine = std::move(idle.back());
        idle.pop_back();
        return engine;
    }

    void MfccEnginePool::release(std::unique_ptr<kernels::MfccEngine> engine)
    {
        std::lock_guard lock(mutex);
        idle.push_back(std::move(engine));
        available.notify_one();
    }

    kernels::AudioFeatures MfccEnginePool::Compute(const std::vector<float>& samples)
    {
        struct Lease
        {
            MfccEnginePool& Pool;
            std::unique_ptr<kernels::MfccEngine> Engine;

            ~Lease() { Pool.release(std::move(Engine)); }
        };

        const Lease lease{*this, acquire()};
        return lease.Engine->Compute(samples);
    }

    LoadedSet LoadSet(const std::filesystem::path& oszPath, MfccEnginePool& pool)
    {
        return LoadSet(osu::OszArchive(oszPath), oszPath.stem().string(), pool);
    }

    LoadedSet LoadSet(const osu::OszArchive& archive, const std::string& name, MfccEnginePool& pool)
    {
        LoadedSet set;
        set.Name = name;
        set.Maps = readStandardMaps(archive);

        if(set.Maps.empty()) throw std::runtime_error("no osu!standard difficulty");

        const std::string wanted = osu::ToLower(set.Maps.front().Map.AudioFilename);
        const osu::ArchiveEntry* audio = archive.Find(wanted);

        if(audio) set.DroppedDiffs = keepMapsUsing(set.Maps, wanted);
        else audio = largestAudio(archive);

        if(!audio) throw std::runtime_error("no audio file");

        const std::vector<float> samples = audio::DecodeMono(archive.Read(*audio), audio->Name, config::SAMPLE_RATE);
        set.FrameCount = kernels::MfccEngine::FrameCount(samples.size());
        kernels::AudioFeatures features = pool.Compute(samples);
        set.Mfcc = std::move(features.Mfcc);
        set.Spectral = std::move(features.Spectral);
        return set;
    }
}
