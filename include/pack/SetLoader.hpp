#pragma once

#include <kernels/Mfcc.hpp>
#include <osu/Beatmap.hpp>
#include <osu/OszArchive.hpp>

#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace osubilstm::pack
{
    struct LoadedMap
    {
        std::string FileName;
        osu::Beatmap Map;
    };

    struct LoadedSet
    {
        std::string Name;
        int FrameCount = 0;
        std::vector<float> Mfcc;
        std::vector<kernels::SpectralFrame> Spectral;
        std::vector<LoadedMap> Maps;
        uint32_t DroppedDiffs = 0;
    };

    class MfccEnginePool
    {
        public:
        explicit MfccEnginePool(int engineCount);

        kernels::AudioFeatures Compute(const std::vector<float>& samples);

        private:
        std::mutex mutex;
        std::condition_variable available;
        std::vector<std::unique_ptr<kernels::MfccEngine>> idle;

        std::unique_ptr<kernels::MfccEngine> acquire();
        void release(std::unique_ptr<kernels::MfccEngine> engine);
    };

    LoadedSet LoadSet(const std::filesystem::path& oszPath, MfccEnginePool& pool);
    LoadedSet LoadSet(const osu::OszArchive& archive, const std::string& name, MfccEnginePool& pool);
}
