#pragma once

#include <gpu/DeviceBuffer.hpp>
#include <kernels/Batch.hpp>
#include <pack/PackReader.hpp>

#include <filesystem>

namespace osubilstm::data
{
    enum class Residency
    {
        Automatic,
        Device,
        PinnedHost,
        Streamed
    };

    class DeviceDataset
    {
        public:
        DeviceDataset(const pack::PackReader& pack, const std::filesystem::path& directory, Residency residency, size_t reservedBytes);

        const kernels::DatasetView& View() const { return view; }

        bool OnDevice() const { return residency == Residency::Device; }

        bool Streamed() const { return residency == Residency::Streamed; }

        Residency Placement() const { return residency; }

        const pack::PackReader& Pack() const { return pack; }

        const std::filesystem::path& PackPath() const { return packPath; }

        size_t DeviceBytes() const { return deviceBytes; }

        double UploadSeconds() const { return uploadSeconds; }

        private:
        const pack::PackReader& pack;
        std::filesystem::path packPath;
        Residency residency;
        kernels::DatasetView view;
        gpu::DeviceBuffer<int8_t> mfcc;
        gpu::PinnedBuffer<int8_t> hostMfcc;
        gpu::DeviceBuffer<pack::MusicFrame> music;
        gpu::PinnedBuffer<pack::MusicFrame> hostMusic;
        gpu::DeviceBuffer<pack::NoteSound> sounds;
        gpu::DeviceBuffer<pack::DiffInfo> infos;
        gpu::DeviceBuffer<uint8_t> pathShapes;
        gpu::DeviceBuffer<uint8_t> mirroredShapes;
        gpu::DeviceBuffer<pack::NoteEvent> events;
        gpu::DeviceBuffer<pack::SliderGeometry> geometry;
        gpu::DeviceBuffer<pack::TimingRecord> timing;
        gpu::DeviceBuffer<pack::DiffRecord> diffs;
        gpu::DeviceBuffer<pack::SetRecord> sets;
        size_t deviceBytes = 0;
        double uploadSeconds = 0.0;

        void uploadToDevice(const std::filesystem::path& packPath, uint64_t offset, uint64_t bytes, void* target);
    };
}
