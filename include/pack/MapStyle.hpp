#pragma once

#include <core/Config.hpp>
#include <kernels/HostMath.hpp>

#include <array>
#include <vector>

namespace osubilstm::pack
{
    using MapStyle = std::array<float, config::N_STYLE>;

    MapStyle ComputeStyle(const std::vector<kernels::HostNote>& notes, double beatMs);
}
