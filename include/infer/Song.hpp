#pragma once

#include <core/PackFormat.hpp>
#include <pack/Statistics.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace osubilstm::infer
{
    struct Song
    {
        std::filesystem::path AudioPath;
        std::vector<std::byte> AudioBytes;
        int Frames = 0;
        std::vector<int8_t> Mfcc;
        std::vector<pack::MusicFrame> Music;

        double DurationMs() const;
    };

    Song LoadSong(const std::filesystem::path& audioPath, const pack::MfccStatistics& statistics);
}
