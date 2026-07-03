#include <data/UringReader.hpp>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace osubilstm::data
{
    namespace
    {
        constexpr size_t CHUNK_BYTES = 4u << 20;
    }

    UringReader::UringReader(const std::filesystem::path& path, unsigned queueDepth) : depth(queueDepth)
    {
        file = ::open(path.c_str(), O_RDONLY);

        if(file < 0) throw std::system_error(errno, std::generic_category(), "open " + path.string());

        const int status = io_uring_queue_init(depth, &ring, 0);

        if(status < 0)
        {
            ::close(file);
            throw std::system_error(-status, std::generic_category(), "io_uring_queue_init");
        }
    }

    UringReader::~UringReader()
    {
        io_uring_queue_exit(&ring);
        ::close(file);
    }

    void UringReader::prepare(uint64_t offset, size_t bytes, void* destination)
    {
        io_uring_sqe* entry = io_uring_get_sqe(&ring);

        if(!entry) throw std::runtime_error("io_uring submission queue full");

        io_uring_prep_read(entry, file, destination, static_cast<unsigned>(bytes), offset);
        io_uring_sqe_set_data64(entry, bytes);
    }

    size_t UringReader::reap()
    {
        io_uring_cqe* completion = nullptr;
        const int status = io_uring_wait_cqe(&ring, &completion);

        if(status < 0) throw std::system_error(-status, std::generic_category(), "io_uring_wait_cqe");

        const int result = completion->res;
        const uint64_t expected = io_uring_cqe_get_data64(completion);
        io_uring_cqe_seen(&ring, completion);

        if(result < 0) throw std::system_error(-result, std::generic_category(), "io_uring read");
        if(static_cast<uint64_t>(result) != expected) throw std::runtime_error("short io_uring read");

        return static_cast<size_t>(result);
    }

    void UringReader::Read(uint64_t offset, size_t bytes, void* destination)
    {
        auto* target = static_cast<std::byte*>(destination);
        size_t submitted = 0;
        size_t completed = 0;
        unsigned inFlight = 0;

        while(completed < bytes)
        {
            const unsigned before = inFlight;

            for(; submitted < bytes && inFlight < depth; ++inFlight)
            {
                const size_t chunk = std::min(CHUNK_BYTES, bytes - submitted);
                prepare(offset + submitted, chunk, target + submitted);
                submitted += chunk;
            }

            if(inFlight != before) io_uring_submit(&ring);

            completed += reap();
            --inFlight;
        }
    }

    void UringReader::ReadMany(std::span<const ReadRequest> requests)
    {
        size_t next = 0;
        size_t completed = 0;
        unsigned inFlight = 0;

        while(completed < requests.size())
        {
            const unsigned before = inFlight;

            for(; next < requests.size() && inFlight < depth; ++inFlight, ++next) prepare(requests[next].Offset, requests[next].Bytes, requests[next].Destination);

            if(inFlight != before) io_uring_submit(&ring);

            reap();
            --inFlight;
            ++completed;
        }
    }
}
