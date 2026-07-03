#include <data/WindowStreamer.hpp>
#include <gpu/Check.hpp>

#include <algorithm>
#include <stdexcept>

namespace osubilstm::data
{
    namespace
    {
        constexpr unsigned STREAM_QUEUE_DEPTH = 64;
    }

    WindowStreamer::WindowStreamer(const pack::PackReader& source, const std::filesystem::path& packPath, const kernels::BatchLayout& batchLayout)
        : pack(source), layout(batchLayout), reader(packPath, STREAM_QUEUE_DEPTH), hasMusic(source.Header().MusicBytes > 0)
    {
        const size_t frames = static_cast<size_t>(layout.Batch) * layout.Window;
        mfcc = gpu::DeviceBuffer<int8_t>(frames * config::N_MFCC);
        music = gpu::DeviceBuffer<pack::MusicFrame>(hasMusic ? frames : 1);

        for(int k = 0; k < 2; ++k)
        {
            hostMfcc[k] = gpu::PinnedBuffer<int8_t>(frames * config::N_MFCC);
            hostMusic[k] = gpu::PinnedBuffer<pack::MusicFrame>(hasMusic ? frames : 1);
        }

        requests.reserve(2 * static_cast<size_t>(layout.Batch));
    }

    void WindowStreamer::Stage(std::span<const kernels::WindowRef> windows, cudaStream_t stream)
    {
        if(static_cast<int>(windows.size()) != layout.Batch) throw std::invalid_argument("one window per batch slot");
        if(pending[slot]) uploaded[slot].Synchronize();

        const pack::PackHeader& header = pack.Header();
        requests.clear();

        for(int b = 0; b < layout.Batch; ++b)
        {
            const pack::SetRecord& set = pack.Sets()[pack.Diffs()[windows[b].Diff].Set];
            const int actual = std::clamp(static_cast<int>(set.FrameCount) - static_cast<int>(windows[b].Start), 0, layout.Window);

            if(actual == 0) continue;

            const uint64_t firstFrame = set.MfccFirstFrame + windows[b].Start;
            const size_t slotFrame = static_cast<size_t>(b) * layout.Window;
            requests.push_back({header.MfccOffset + firstFrame * config::N_MFCC, static_cast<uint32_t>(actual * config::N_MFCC), hostMfcc[slot].Data() + slotFrame * config::N_MFCC});

            if(hasMusic) requests.push_back({header.MusicOffset + firstFrame * sizeof(pack::MusicFrame), static_cast<uint32_t>(actual * sizeof(pack::MusicFrame)), hostMusic[slot].Data() + slotFrame});
        }

        reader.ReadMany(requests);
        gpu::ThrowIfFailed(cudaMemcpyAsync(mfcc.Data(), hostMfcc[slot].Data(), mfcc.Bytes(), cudaMemcpyHostToDevice, stream), "upload streamed mfcc");

        if(hasMusic) gpu::ThrowIfFailed(cudaMemcpyAsync(music.Data(), hostMusic[slot].Data(), music.Bytes(), cudaMemcpyHostToDevice, stream), "upload streamed music");

        uploaded[slot].Record(stream);
        pending[slot] = true;
        slot ^= 1;
    }
}
