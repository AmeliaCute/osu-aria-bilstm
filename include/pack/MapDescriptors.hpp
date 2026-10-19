#pragma once

#include <core/PackFormat.hpp>
#include <osu/Beatmap.hpp>

#include <array>
#include <map>
#include <vector>

namespace osubilstm::pack
{
    enum Descriptor
    {
        DESC_DENSITY,
        DESC_SLIDERS,
        DESC_TRIPLETS,
        DESC_STREAMS,
        DESC_SPACING,
        DESC_SPACING_SPREAD,
        DESC_JUMPS,
        DESC_STACKS,
        DESC_SHARP_ANGLES,
        DESC_FLOW,
        DESC_PLAYFIELD,
        DESC_BURSTS,
        DESC_OFFBEAT,
        DESC_FINE_SNAP,
        DESC_REPEAT_SLIDERS,
        DESC_SV_SPREAD,
        DESC_SV_MEAN,
        DESC_SLIDER_COMPLEXITY,
        DESC_SLIDER_LENGTH,
        DESC_SLIDER_BEATS,
        DESC_HITSOUNDS,
        DESC_COMBO_LENGTH,
        DESC_SPINNERS,
        DESC_KIAI,
        DESC_TIMING_CHANGES,
        DESC_SV_CHANGES,
        DESCRIPTOR_COUNT
    };

    static_assert(DESCRIPTOR_COUNT == config::N_DESCRIPTORS);

    struct TagVote
    {
        int TagId = 0;
        int Count = 0;
    };

    using DescriptorValues = std::array<double, config::N_DESCRIPTORS>;

    DescriptorValues DescribeMap(const osu::Beatmap& map, const DiffRecord& record);
    DiffInfo QuantizeInfo(const DescriptorValues& descriptors, const std::vector<TagVote>& votes);
    void ApplyTagVotes(DiffInfo& info, const std::vector<TagVote>& votes);
    double DescriptorValue(const DiffInfo& info, int descriptor);
    const char* DescriptorName(int descriptor);
    const char* TagName(int tagIndex);
}
