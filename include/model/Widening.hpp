#pragma once

#include <model/ParameterLayout.hpp>

#include <cstdint>
#include <vector>

namespace osubilstm::model
{
    std::vector<float> WidenParameters(const ParameterLayout& source, const std::vector<float>& parameters, const ParameterLayout& target, uint32_t seed);
}
