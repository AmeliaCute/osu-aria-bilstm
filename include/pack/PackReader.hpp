#pragma once

#include <pack/Format.hpp>
#include <pack/Statistics.hpp>

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace osubilstm::pack
{
    class PackReader
    {
        public:
        explicit PackReader(const std::filesystem::path& directory);
        ~PackReader();
        PackReader(const PackReader&) = delete;
        PackReader& operator=(const PackReader&) = delete;

        const IndexHeader& Index() const { return index; }

        const PackHeader& Header() const { return header; }

        std::span<const SetRecord> Sets() const { return sets; }

        std::span<const DiffRecord> Diffs() const { return diffs; }

        std::span<const int8_t> Mfcc() const;
        std::span<const NoteEvent> Events() const;
        std::span<const SliderGeometry> Geometry() const;
        std::span<const TimingRecord> Timing() const;
        std::span<const MusicFrame> Music() const;
        std::span<const DiffInfo> Infos() const;
        std::span<const SliderPath> Paths() const;
        std::span<const ShapePrototype> Prototypes() const;
        std::span<const NoteSound> Sounds() const;
        std::span<const MusicFrame> SetMusic(const SetRecord& set) const;
        std::span<const int8_t> SetMfcc(const SetRecord& set) const;
        std::string_view String(uint32_t offset) const;
        MfccStatistics Statistics() const;

        std::span<const std::byte> Mapped() const { return {mapped, mappedBytes}; }

        private:
        const std::byte* mapped = nullptr;
        size_t mappedBytes = 0;
        PackHeader header;
        IndexHeader index;
        std::vector<SetRecord> sets;
        std::vector<DiffRecord> diffs;
        std::vector<char> strings;

        void mapPack(const std::filesystem::path& path);
        void readIndex(const std::filesystem::path& path);

        template <typename T>
        std::span<const T> section(uint64_t offset, uint64_t bytes) const
        {
            return {reinterpret_cast<const T*>(mapped + offset), bytes / sizeof(T)};
        }
    };
}
