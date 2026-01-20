#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace osubilstm::audio
{
    void QuietLogs();
    std::vector<float> DecodeMono(std::span<const std::byte> encoded, const std::string& nameHint, int sampleRate);
}
