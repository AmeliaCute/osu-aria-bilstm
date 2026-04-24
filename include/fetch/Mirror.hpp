#pragma once

#include <cstddef>
#include <cstdint>
#include <fetch/Http.hpp>
#include <vector>

namespace osubilstm::fetch
{
    std::vector<std::byte> DownloadSet(HttpClient& client, uint32_t setId);
}
