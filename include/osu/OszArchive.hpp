#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace osubilstm::osu
{
    struct ArchiveEntry
    {
        std::string Name;
        std::string LowerName;
        uint64_t LocalHeaderOffset = 0;
        uint64_t CompressedSize = 0;
        uint64_t UncompressedSize = 0;
        uint16_t Method = 0;
    };

    class OszArchive
    {
        public:
        explicit OszArchive(const std::filesystem::path& path);
        explicit OszArchive(std::vector<std::byte> archiveBytes);

        const std::vector<ArchiveEntry>& Entries() const { return entries; }

        const ArchiveEntry* Find(std::string_view lowerName) const;
        std::vector<std::byte> Read(const ArchiveEntry& entry) const;
        std::string ReadText(const ArchiveEntry& entry) const;

        private:
        std::vector<std::byte> bytes;
        std::vector<ArchiveEntry> entries;

        void parseCentralDirectory();
        size_t findEndOfCentralDirectory() const;
    };

    std::string ToLower(std::string_view text);
}
