#include <data/DeviceDataset.hpp>
#include <data/UringReader.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <pack/PackWriter.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <span>

namespace osubilstm::data
{
    namespace
    {
        constexpr size_t STAGING_BYTES = 64u << 20;

        template <typename T>
        gpu::DeviceBuffer<T> upload(std::span<const T> source, size_t& total)
        {
            gpu::DeviceBuffer<T> buffer(std::max<size_t>(source.size(), 1));
            gpu::ThrowIfFailed(cudaMemcpy(buffer.Data(), source.data(), source.size_bytes(), cudaMemcpyHostToDevice), "upload pack section");
            total += buffer.Bytes();
            return buffer;
        }

        bool fitsOnDevice(size_t bytes, size_t reservedBytes)
        {
            size_t free = 0;
            size_t total = 0;
            gpu::ThrowIfFailed(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
            return free > bytes + reservedBytes;
        }
    }

    DeviceDataset::DeviceDataset(const pack::PackReader& pack, const std::filesystem::path& directory, Residency residency, size_t reservedBytes)
    {
        const auto start = std::chrono::steady_clock::now();
        const std::filesystem::path packPath = pack::PackWriter::PackPath(directory);
        events = upload(pack.Events(), deviceBytes);
        geometry = upload(pack.Geometry(), deviceBytes);
        timing = upload(pack.Timing(), deviceBytes);
        diffs = upload(pack.Diffs(), deviceBytes);
        sets = upload(pack.Sets(), deviceBytes);
        onDevice = residency == Residency::Device || (residency == Residency::Automatic && fitsOnDevice(pack.Header().MfccBytes, reservedBytes));

        if(onDevice) uploadMfccToDevice(pack, packPath);
        else loadMfccToPinned(pack, packPath);

        view.Events = events.Data();
        view.Geometry = geometry.Data();
        view.Timing = timing.Data();
        view.Diffs = diffs.Data();
        view.Sets = sets.Data();
        view.Mfcc = onDevice ? mfcc.Data() : hostMfcc.DeviceView();
        uploadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    void DeviceDataset::uploadMfccToDevice(const pack::PackReader& pack, const std::filesystem::path& packPath)
    {
        const size_t bytes = pack.Header().MfccBytes;
        mfcc = gpu::DeviceBuffer<int8_t>(bytes);
        deviceBytes += bytes;
        UringReader reader(packPath);
        gpu::Stream stream;
        std::array<gpu::PinnedBuffer<int8_t>, 2> staging{gpu::PinnedBuffer<int8_t>(STAGING_BYTES), gpu::PinnedBuffer<int8_t>(STAGING_BYTES)};
        std::array<gpu::Event, 2> copied{gpu::Event(), gpu::Event()};
        std::array<bool, 2> pending{false, false};
        int slot = 0;

        for(size_t offset = 0; offset < bytes; offset += STAGING_BYTES)
        {
            const size_t chunk = std::min(STAGING_BYTES, bytes - offset);

            if(pending[slot]) copied[slot].Synchronize();

            reader.Read(pack.Header().MfccOffset + offset, chunk, staging[slot].Data());
            gpu::ThrowIfFailed(cudaMemcpyAsync(mfcc.Data() + offset, staging[slot].Data(), chunk, cudaMemcpyHostToDevice, stream.Get()), "upload mfcc chunk");
            copied[slot].Record(stream.Get());
            pending[slot] = true;
            slot ^= 1;
        }

        stream.Synchronize();
    }

    void DeviceDataset::loadMfccToPinned(const pack::PackReader& pack, const std::filesystem::path& packPath)
    {
        hostMfcc = gpu::PinnedBuffer<int8_t>(pack.Header().MfccBytes, true);
        UringReader reader(packPath);
        reader.Read(pack.Header().MfccOffset, pack.Header().MfccBytes, hostMfcc.Data());
    }
}
