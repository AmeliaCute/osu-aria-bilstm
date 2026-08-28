#pragma once

#include <core/Config.hpp>
#include <pack/PackReader.hpp>

#include <array>

namespace osubilstm::infer
{
    struct DifficultyPrior
    {
        double CircleSize = 4.0;
        double ApproachRate = 9.0;
        double OverallDifficulty = 8.0;
        double HpDrainRate = 5.0;
        double SliderMultiplier = 1.6;
        double SliderTickRate = 1.0;
        double Density = 1.6;
        std::array<float, config::N_STYLE> Style{0.35f, 0.05f, 0.1f, 0.3f};
        int Samples = 0;
    };

    DifficultyPrior PriorForStars(const pack::PackReader& pack, double stars);
}
