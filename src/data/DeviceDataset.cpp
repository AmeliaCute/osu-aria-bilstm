#include <data/DeviceDataset.hpp>
#include <data/UringReader.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <pack/PackWriter.hpp>
#include <pack/ShapeClusters.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <span>
#include <string>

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

        constexpr size_t HOST_SHARE_DIVISOR = 2;

        std::vector<uint8_t> pathShapesOf(const pack::PackReader& pack)
        {
            std::vector<uint8_t> shapes;

            if(pack.Prototypes().empty()) return shapes;

            shapes.reserve(pack.Paths().size());

            for(const pack::SliderPath& path : pack.Paths()) shapes.push_back(path.Count > 0 ? path.Shape : kernels::NO_PATH_SHAPE);

            return shapes;
        }

        std::vector<uint8_t> mirroredShapesOf(const pack::PackReader& pack)
        {
            std::vector<uint8_t> mirrored;

            for(const pack::ShapePrototype& prototype : pack.Prototypes())
            {
                osu::PathSignature signature{};

                for(int k = 0; k < osu::PATH_SAMPLES; ++k)
                {
                    signature[2 * k] = prototype.Signature[2 * k];
                    signature[2 * k + 1] = -prototype.Signature[2 * k + 1];
                }

                mirrored.push_back(static_cast<uint8_t>(pack::NearestShape(signature, pack.Prototypes())));
            }

            return mirrored;
        }

        bool fitsOnDevice(size_t bytes, size_t reservedBytes)
        {
            size_t free = 0;
            size_t total = 0;
            gpu::ThrowIfFailed(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
            return free > bytes + reservedBytes;
        }

        size_t availableHostBytes()
        {
            std::ifstream meminfo("/proc/meminfo");
            std::string key;
            size_t kilobytes = 0;
            std::string unit;

            while(meminfo >> key >> kilobytes >> unit)
            {
                if(key == "MemAvailable:") return kilobytes * 1024;
            }

            return 0;
        }

        Residency choose(Residency requested, size_t bytes, size_t reservedBytes)
        {
            if(requested != Residency::Automatic) return requested;
            if(fitsOnDevice(bytes, reservedBytes)) return Residency::Device;

            return bytes < availableHostBytes() / HOST_SHARE_DIVISOR ? Residency::PinnedHost : Residency::Streamed;
        }
    }

    DeviceDataset::DeviceDataset(const pack::PackReader& source, const std::filesystem::path& directory, Residency requested, size_t reservedBytes)
        : pack(source), packPath(pack::PackWriter::PackPath(directory)), residency(choose(requested, source.Header().MfccBytes + source.Header().MusicBytes, reservedBytes))
    {
        const auto start = std::chrono::steady_clock::now();
        const pack::PackHeader& header = pack.Header();
        events = upload(pack.Events(), deviceBytes);
        geometry = upload(pack.Geometry(), deviceBytes);
        timing = upload(pack.Timing(), deviceBytes);
        diffs = upload(pack.Diffs(), deviceBytes);
        sets = upload(pack.Sets(), deviceBytes);
        sounds = upload(pack.Sounds(), deviceBytes);
        infos = upload(pack.Infos(), deviceBytes);
        const std::vector<uint8_t> shapes = pathShapesOf(pack);
        const std::vector<uint8_t> mirrored = mirroredShapesOf(pack);
        pathShapes = upload(std::span<const uint8_t>(shapes), deviceBytes);
        mirroredShapes = upload(std::span<const uint8_t>(mirrored), deviceBytes);
        if(residency == Residency::Device)
        {
            mfcc = gpu::DeviceBuffer<int8_t>(header.MfccBytes);
            music = gpu::DeviceBuffer<pack::MusicFrame>(header.MusicBytes / sizeof(pack::MusicFrame));
            uploadToDevice(packPath, header.MfccOffset, header.MfccBytes, mfcc.Data());
            uploadToDevice(packPath, header.MusicOffset, header.MusicBytes, music.Data());
            deviceBytes += mfcc.Bytes() + music.Bytes();
        }
        else if(residency == Residency::PinnedHost)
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
        view.Infos = pack.Infos().empty() ? nullptr : infos.Data();
        view.PathShapes = shapes.empty() ? nullptr : pathShapes.Data();
        view.MirroredShapes = mirrored.empty() ? nullptr : mirroredShapes.Data();
        view.Mfcc = residency == Residency::Device ? mfcc.Data() : (residency == Residency::PinnedHost ? hostMfcc.DeviceView() : nullptr);
        view.Music = header.MusicBytes == 0 || residency == Residency::Streamed ? nullptr : (residency == Residency::Device ? music.Data() : hostMusic.DeviceView());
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
