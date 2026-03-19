#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <liburing.h>

namespace osubilstm::data
{
    class UringReader
    {
        public:
        explicit UringReader(const std::filesystem::path& path, unsigned queueDepth = 16);
        ~UringReader();
        UringReader(const UringReader&) = delete;
        UringReader& operator=(const UringReader&) = delete;

        void Read(uint64_t offset, size_t bytes, void* destination);

        private:
        int file = -1;
        unsigned depth;
        io_uring ring{};

        void submit(uint64_t offset, size_t bytes, std::byte* destination);
        size_t reap();
    };
}
