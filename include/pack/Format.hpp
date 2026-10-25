#pragma once

#include <core/Config.hpp>
#include <core/PackFormat.hpp>

#include <cstdint>

namespace osubilstm::pack
{
    inline constexpr uint64_t PACK_MAGIC = 0x314B4341504C424FULL;
    inline constexpr uint64_t INDEX_MAGIC = 0x3158444E494C424FULL;
    inline constexpr uint32_t FORMAT_VERSION = 3;
    inline constexpr uint32_t MUSIC_FORMAT_VERSION = 2;
    inline constexpr uint32_t OLDEST_FORMAT_VERSION = 1;
    inline constexpr uint64_t SECTION_ALIGNMENT = 4096;

    struct PackHeader
    {
        uint64_t Magic = PACK_MAGIC;
        uint32_t Version = FORMAT_VERSION;
        uint32_t Reserved = 0;
        uint64_t MfccOffset = 0;
        uint64_t MfccBytes = 0;
        uint64_t EventsOffset = 0;
        uint64_t EventsBytes = 0;
        uint64_t GeometryOffset = 0;
        uint64_t GeometryBytes = 0;
        uint64_t TimingOffset = 0;
        uint64_t TimingBytes = 0;
        uint64_t TotalFrames = 0;
        uint64_t MusicOffset = 0;
        uint64_t MusicBytes = 0;
        uint64_t SoundsOffset = 0;
        uint64_t SoundsBytes = 0;
        uint64_t InfoOffset = 0;
        uint64_t InfoBytes = 0;
        uint64_t PathsOffset = 0;
        uint64_t PathsBytes = 0;
        uint64_t PrototypesOffset = 0;
        uint64_t PrototypesBytes = 0;
    };

    struct IndexHeader
    {
        uint64_t Magic = INDEX_MAGIC;
        uint32_t Version = FORMAT_VERSION;
        uint32_t SetCount = 0;
        uint32_t DiffCount = 0;
        uint32_t DroppedDiffs = 0;
        uint64_t EventCount = 0;
        uint64_t GeometryCount = 0;
        uint64_t TimingCount = 0;
        uint64_t TotalFrames = 0;
        uint64_t StringBytes = 0;
        uint64_t PackBytes = 0;
        double ClipFraction = 0.0;
        double QuantizationRms = 0.0;
        double Mean[config::N_MFCC] = {};
        double StdDev[config::N_MFCC] = {};
    };

    constexpr uint64_t AlignSection(uint64_t offset)
    {
        return (offset + SECTION_ALIGNMENT - 1) / SECTION_ALIGNMENT * SECTION_ALIGNMENT;
    }
}
