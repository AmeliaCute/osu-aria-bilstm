#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace osubilstm::osu
{
    struct OszEntry
    {
        std::string Name;
        std::vector<std::byte> Data;
    };

    void WriteOsz(const std::filesystem::path& path, std::span<const OszEntry> entries);
}
