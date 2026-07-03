#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <liburing.h>
#include <span>

namespace osubilstm::data
{
    struct ReadRequest
    {
        uint64_t Offset;
        uint32_t Bytes;
        void* Destination;
    };

    class UringReader
    {
        public:
        explicit UringReader(const std::filesystem::path& path, unsigned queueDepth = 16);
        ~UringReader();
        UringReader(const UringReader&) = delete;
        UringReader& operator=(const UringReader&) = delete;

        void Read(uint64_t offset, size_t bytes, void* destination);
        void ReadMany(std::span<const ReadRequest> requests);

        private:
        int file = -1;
        unsigned depth;
        io_uring ring{};

        void prepare(uint64_t offset, size_t bytes, void* destination);
        size_t reap();
    };
}
