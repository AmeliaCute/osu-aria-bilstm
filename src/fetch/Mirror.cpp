#include <array>
#include <cstring>
#include <fetch/Mirror.hpp>
#include <stdexcept>
#include <string>

namespace osubilstm::fetch
{
    namespace
    {
        constexpr size_t MINIMUM_ARCHIVE_BYTES = 1024;
        constexpr std::array<const char*, 2> MIRRORS = {"https://mirror.nekoha.moe/api4/download/{}?noVideo=1", "https://osu.direct/api/d/{}?noVideo=1"};

        std::string mirrorUrl(const char* pattern, uint32_t setId)
        {
            std::string url = pattern;
            url.replace(url.find("{}"), 2, std::to_string(setId));
            return url;
        }

        bool looksLikeZip(const std::string& body)
        {
            return body.size() >= MINIMUM_ARCHIVE_BYTES && body.compare(0, 2, "PK") == 0;
        }
    }

    std::vector<std::byte> DownloadSet(HttpClient& client, uint32_t setId)
    {
        RetryPolicy policy;
        policy.Attempts = 3;

        for(const char* pattern : MIRRORS)
        {
            const std::optional<std::string> body = client.Get(mirrorUrl(pattern, setId), {}, policy);

            if(!body || !looksLikeZip(*body)) continue;

            std::vector<std::byte> bytes(body->size());
            std::memcpy(bytes.data(), body->data(), body->size());
            return bytes;
        }

        throw std::runtime_error("no mirror served set " + std::to_string(setId));
    }
}
