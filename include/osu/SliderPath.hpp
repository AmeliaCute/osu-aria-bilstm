#pragma once

#include <osu/Beatmap.hpp>

#include <array>
#include <vector>

namespace osubilstm::osu
{
    inline constexpr int PATH_SAMPLES = 16;

    struct PathPoint
    {
        double X = 0.0;
        double Y = 0.0;
    };

    using PathSignature = std::array<float, 2 * PATH_SAMPLES>;

    std::vector<PathPoint> EvaluateSliderPath(const HitObject& object);
    double PathLength(const std::vector<PathPoint>& path);
    PathSignature NormalizedSignature(const std::vector<PathPoint>& path, double& rotation, double& scale);
}
