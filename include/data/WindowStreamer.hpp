#pragma once

#include <data/UringReader.hpp>
#include <gpu/DeviceBuffer.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Batch.hpp>
#include <pack/PackReader.hpp>

#include <array>
#include <filesystem>
#include <span>
#include <vector>

namespace osubilstm::data
{
    class WindowStreamer
    {
        public:
        WindowStreamer(const pack::PackReader& pack, const std::filesystem::path& packPath, const kernels::BatchLayout& layout);

        void Stage(std::span<const kernels::WindowRef> windows, cudaStream_t stream);

        const int8_t* Mfcc() const { return mfcc.Data(); }

        const pack::MusicFrame* Music() const { return hasMusic ? music.Data() : nullptr; }

        private:
        const pack::PackReader& pack;
        kernels::BatchLayout layout;
        UringReader reader;
        bool hasMusic;
        std::array<gpu::PinnedBuffer<int8_t>, 2> hostMfcc;
        std::array<gpu::PinnedBuffer<pack::MusicFrame>, 2> hostMusic;
        std::array<gpu::Event, 2> uploaded;
        std::array<bool, 2> pending{false, false};
        gpu::DeviceBuffer<int8_t> mfcc;
        gpu::DeviceBuffer<pack::MusicFrame> music;
        std::vector<ReadRequest> requests;
        int slot = 0;
    };
}
