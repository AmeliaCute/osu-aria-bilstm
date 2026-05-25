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
        const pack::PackHeader& header = pack.Header();
        events = upload(pack.Events(), deviceBytes);
        geometry = upload(pack.Geometry(), deviceBytes);
        timing = upload(pack.Timing(), deviceBytes);
        diffs = upload(pack.Diffs(), deviceBytes);
        sets = upload(pack.Sets(), deviceBytes);
        sounds = upload(pack.Sounds(), deviceBytes);
        onDevice = residency == Residency::Device || (residency == Residency::Automatic && fitsOnDevice(header.MfccBytes + header.MusicBytes, reservedBytes));

        if(onDevice)
        {
            mfcc = gpu::DeviceBuffer<int8_t>(header.MfccBytes);
            music = gpu::DeviceBuffer<pack::MusicFrame>(header.MusicBytes / sizeof(pack::MusicFrame));
            uploadToDevice(packPath, header.MfccOffset, header.MfccBytes, mfcc.Data());
            uploadToDevice(packPath, header.MusicOffset, header.MusicBytes, music.Data());
            deviceBytes += mfcc.Bytes() + music.Bytes();
        }
        else
        {
            UringReader reader(packPath);
            hostMfcc = gpu::PinnedBuffer<int8_t>(header.MfccBytes, true);
            hostMusic = gpu::PinnedBuffer<pack::MusicFrame>(header.MusicBytes / sizeof(pack::MusicFrame), true);
            reader.Read(header.MfccOffset, header.MfccBytes, hostMfcc.Data());

            if(header.MusicBytes > 0) reader.Read(header.MusicOffset, header.MusicBytes, hostMusic.Data());
        }

        view.Events = events.Data();
        view.Geometry = geometry.Data();
        view.Timing = timing.Data();
        view.Diffs = diffs.Data();
        view.Sets = sets.Data();
        view.Sounds = pack.Sounds().empty() ? nullptr : sounds.Data();
        view.Mfcc = onDevice ? mfcc.Data() : hostMfcc.DeviceView();
        view.Music = header.MusicBytes == 0 ? nullptr : (onDevice ? music.Data() : hostMusic.DeviceView());
        uploadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    void DeviceDataset::uploadToDevice(const std::filesystem::path& packPath, uint64_t offset, uint64_t bytes, void* target)
    {
        if(bytes == 0) return;

        UringReader reader(packPath);
        gpu::Stream stream;
        std::array<gpu::PinnedBuffer<int8_t>, 2> staging{gpu::PinnedBuffer<int8_t>(STAGING_BYTES), gpu::PinnedBuffer<int8_t>(STAGING_BYTES)};
        std::array<gpu::Event, 2> copied{gpu::Event(), gpu::Event()};
        std::array<bool, 2> pending{false, false};
        auto* destination = static_cast<unsigned char*>(target);
        int slot = 0;

        for(uint64_t position = 0; position < bytes; position += STAGING_BYTES)
        {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(STAGING_BYTES, bytes - position));

            if(pending[slot]) copied[slot].Synchronize();

            reader.Read(offset + position, chunk, staging[slot].Data());
            gpu::ThrowIfFailed(cudaMemcpyAsync(destination + position, staging[slot].Data(), chunk, cudaMemcpyHostToDevice, stream.Get()), "upload pack chunk");
            copied[slot].Record(stream.Get());
            pending[slot] = true;
            slot ^= 1;
        }

        stream.Synchronize();
    }
}
