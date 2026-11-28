#pragma once

#include <osu/Beatmap.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace osubilstm::osu
{
    struct FingerprintReport
    {
        uint64_t Key = 0;
        int Checked = 0;
        int Marked = 0;
        double Score = 0.0;
        std::vector<int> UnmarkedTimesMs;
    };

    uint64_t AudioKey(std::span<const std::byte> audio);
    void EmbedFingerprint(Beatmap& map, uint64_t key, const std::function<bool(int)>& generated);
    FingerprintReport CheckFingerprint(const Beatmap& map, uint64_t key);
}
