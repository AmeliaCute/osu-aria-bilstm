#pragma once

#include <core/PackFormat.hpp>
#include <osu/Beatmap.hpp>

#include <string>
#include <vector>

namespace osubilstm::pack
{
    struct EncodedDiff
    {
        DiffRecord Record{};
        std::vector<NoteEvent> Events;
        std::vector<NoteSound> Sounds;
        std::vector<SliderGeometry> Geometry;
        std::vector<SliderPath> Paths;
        DiffInfo Info{};
        std::vector<TimingRecord> Timing;
        std::string Creator;
        std::string Version;
    };

    int MsToFrame(double timeMs);
    EncodedDiff EncodeDiff(const osu::Beatmap& map, int frameCount);
}
