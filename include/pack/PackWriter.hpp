#pragma once

#include <pack/Format.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/Statistics.hpp>

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace osubilstm::pack
{
    struct EncodedSet
    {
        std::string Name;
        uint32_t FrameCount = 0;
        std::vector<int8_t> Mfcc;
        std::vector<MusicFrame> Music;
        std::vector<EncodedDiff> Diffs;
    };

    struct PackSummary
    {
        uint64_t PackBytes = 0;
        uint64_t IndexBytes = 0;
        PackHeader Pack;
        IndexHeader Index;
    };

    class PackWriter
    {
        public:
        PackWriter(const std::filesystem::path& directory, const MfccStatistics& statistics);
        ~PackWriter();
        PackWriter(const PackWriter&) = delete;
        PackWriter& operator=(const PackWriter&) = delete;

        void Append(const EncodedSet& set);
        PackSummary Finish(const QuantizationTally& tally, uint32_t droppedDiffs);

        static std::filesystem::path PackPath(const std::filesystem::path& directory);
        static std::filesystem::path IndexPath(const std::filesystem::path& directory);

        private:
        std::filesystem::path directory;
        int packFile = -1;
        int musicFile = -1;
        uint64_t writtenBytes = 0;
        IndexHeader index;
        std::vector<SetRecord> sets;
        std::vector<DiffRecord> diffs;
        std::vector<NoteEvent> events;
        std::vector<NoteSound> sounds;
        std::vector<SliderGeometry> geometry;
        std::vector<DiffInfo> infos;
        std::vector<SliderPath> paths;
        std::vector<TimingRecord> timing;
        std::vector<char> strings;

        uint32_t addString(const std::string& text);
        void appendDiff(const EncodedDiff& diff, uint32_t setIndex);
        void writeAll(const void* data, size_t bytes);
        void appendMusic(const EncodedSet& set);
        uint64_t copyMusicSection();
        uint64_t writeSection(const void* data, size_t bytes);
        void writeIndex(const std::filesystem::path& path) const;
    };
}
