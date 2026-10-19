#pragma once

#include <core/PackFormat.hpp>
#include <osu/Beatmap.hpp>
#include <osu/SliderPath.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace osubilstm::pack
{
    osu::HitObject PathObject(const SliderPath& path);
    std::vector<ShapePrototype> ClusterShapes(std::span<SliderPath> paths, int clusters, uint32_t seed);
    int NearestShape(const osu::PathSignature& signature, std::span<const ShapePrototype> prototypes);
}
