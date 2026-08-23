#pragma once

#include <osu/Beatmap.hpp>

#include <string>

namespace osubilstm::osu
{
    struct BeatmapMetadata
    {
        std::string Title = "Untitled";
        std::string Artist = "Unknown";
        std::string Source;
        std::string Tags = "osu-bilstm";
        int PreviewTimeMs = -1;
    };

    std::string FormatBeatmap(const Beatmap& map, const BeatmapMetadata& metadata);
    std::string SafeFileName(std::string_view text);
}
