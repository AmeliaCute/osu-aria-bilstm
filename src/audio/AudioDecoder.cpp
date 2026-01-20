#include <audio/AudioDecoder.hpp>

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace osubilstm::audio
{
    namespace
    {
        constexpr int IO_BUFFER_BYTES = 1 << 16;
        constexpr int FLUSH_SAMPLES = 256;

        struct MemorySource
        {
            std::span<const std::byte> Bytes;
            size_t Position = 0;
        };

        int readPacket(void* opaque, uint8_t* target, int capacity)
        {
            MemorySource& source = *static_cast<MemorySource*>(opaque);
            const size_t remaining = source.Bytes.size() - source.Position;

            if(remaining == 0) return AVERROR_EOF;

            const size_t count = std::min(remaining, static_cast<size_t>(capacity));
            std::memcpy(target, source.Bytes.data() + source.Position, count);
            source.Position += count;
            return static_cast<int>(count);
        }

        int64_t seekSource(void* opaque, int64_t offset, int whence)
        {
            MemorySource& source = *static_cast<MemorySource*>(opaque);
            const int64_t size = static_cast<int64_t>(source.Bytes.size());

            if(whence & AVSEEK_SIZE) return size;

            const int64_t base = (whence & 3) == SEEK_CUR ? static_cast<int64_t>(source.Position) : (whence & 3) == SEEK_END ? size
                                                                                                                             : 0;
            const int64_t target = base + offset;

            if(target < 0 || target > size) return -1;

            source.Position = static_cast<size_t>(target);
            return target;
        }

        struct IoDeleter
        {
            void operator()(AVIOContext* context) const
            {
                av_freep(&context->buffer);
                avio_context_free(&context);
            }
        };

        struct FormatDeleter
        {
            void operator()(AVFormatContext* context) const { avformat_close_input(&context); }
        };

        struct CodecDeleter
        {
            void operator()(AVCodecContext* context) const { avcodec_free_context(&context); }
        };

        struct ResamplerDeleter
        {
            void operator()(SwrContext* context) const { swr_free(&context); }
        };

        struct PacketDeleter
        {
            void operator()(AVPacket* packet) const { av_packet_free(&packet); }
        };

        struct FrameDeleter
        {
            void operator()(AVFrame* frame) const { av_frame_free(&frame); }
        };

        void throwIf(bool failed, const char* what)
        {
            if(failed) throw std::runtime_error(std::string("FFmpeg: ") + what);
        }

        std::unique_ptr<AVIOContext, IoDeleter> openIo(MemorySource& source)
        {
            auto* buffer = static_cast<unsigned char*>(av_malloc(IO_BUFFER_BYTES));
            throwIf(buffer == nullptr, "av_malloc failed");
            AVIOContext* context = avio_alloc_context(buffer, IO_BUFFER_BYTES, 0, &source, readPacket, nullptr, seekSource);

            if(context == nullptr) av_free(buffer);

            throwIf(context == nullptr, "avio_alloc_context failed");
            return std::unique_ptr<AVIOContext, IoDeleter>(context);
        }

        std::unique_ptr<SwrContext, ResamplerDeleter> openResampler(const AVCodecContext& codec, int sampleRate)
        {
            SwrContext* resampler = swr_alloc();
            throwIf(resampler == nullptr, "swr_alloc failed");
            std::unique_ptr<SwrContext, ResamplerDeleter> owned(resampler);
            const AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
            av_opt_set_chlayout(resampler, "in_chlayout", &codec.ch_layout, 0);
            av_opt_set_chlayout(resampler, "out_chlayout", &mono, 0);
            av_opt_set_int(resampler, "in_sample_rate", codec.sample_rate, 0);
            av_opt_set_int(resampler, "out_sample_rate", sampleRate, 0);
            av_opt_set_sample_fmt(resampler, "in_sample_fmt", codec.sample_fmt, 0);
            av_opt_set_sample_fmt(resampler, "out_sample_fmt", AV_SAMPLE_FMT_FLT, 0);
            throwIf(swr_init(resampler) < 0, "swr_init failed");
            return owned;
        }

        void convertFrame(SwrContext* resampler, const AVFrame& frame, int inputRate, int sampleRate, std::vector<float>& output)
        {
            const int capacity = static_cast<int>(av_rescale_rnd(swr_get_delay(resampler, inputRate) + frame.nb_samples, sampleRate, inputRate, AV_ROUND_UP));
            const size_t offset = output.size();
            output.resize(offset + static_cast<size_t>(capacity));
            auto* target = reinterpret_cast<uint8_t*>(output.data() + offset);
            const int converted = swr_convert(resampler, &target, capacity, const_cast<const uint8_t**>(frame.extended_data), frame.nb_samples);
            output.resize(offset + static_cast<size_t>(std::max(converted, 0)));
        }

        void flushResampler(SwrContext* resampler, std::vector<float>& output)
        {
            while(true)
            {
                const size_t offset = output.size();
                output.resize(offset + FLUSH_SAMPLES);
                auto* target = reinterpret_cast<uint8_t*>(output.data() + offset);
                const int converted = swr_convert(resampler, &target, FLUSH_SAMPLES, nullptr, 0);
                output.resize(offset + static_cast<size_t>(std::max(converted, 0)));

                if(converted <= 0) return;
            }
        }
    }

    std::vector<float> DecodeMono(std::span<const std::byte> encoded, const std::string& nameHint, int sampleRate)
    {
        QuietLogs();
        MemorySource source{encoded, 0};
        std::unique_ptr<AVIOContext, IoDeleter> io = openIo(source);
        AVFormatContext* rawFormat = avformat_alloc_context();
        throwIf(rawFormat == nullptr, "avformat_alloc_context failed");
        rawFormat->pb = io.get();
        rawFormat->flags |= AVFMT_FLAG_CUSTOM_IO;
        throwIf(avformat_open_input(&rawFormat, nameHint.c_str(), nullptr, nullptr) < 0, "cannot open audio");
        std::unique_ptr<AVFormatContext, FormatDeleter> format(rawFormat);
        throwIf(avformat_find_stream_info(format.get(), nullptr) < 0, "cannot find stream info");

        const int streamIndex = av_find_best_stream(format.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
        throwIf(streamIndex < 0, "no audio stream");
        const AVCodecParameters* parameters = format->streams[streamIndex]->codecpar;
        const AVCodec* decoder = avcodec_find_decoder(parameters->codec_id);
        throwIf(decoder == nullptr, "unsupported codec");

        std::unique_ptr<AVCodecContext, CodecDeleter> codec(avcodec_alloc_context3(decoder));
        throwIf(codec == nullptr, "avcodec_alloc_context3 failed");
        avcodec_parameters_to_context(codec.get(), parameters);
        throwIf(avcodec_open2(codec.get(), decoder, nullptr) < 0, "cannot open codec");

        std::unique_ptr<SwrContext, ResamplerDeleter> resampler = openResampler(*codec, sampleRate);
        std::unique_ptr<AVPacket, PacketDeleter> packet(av_packet_alloc());
        std::unique_ptr<AVFrame, FrameDeleter> frame(av_frame_alloc());
        std::vector<float> output;
        output.reserve(static_cast<size_t>(sampleRate) * 300);

        while(av_read_frame(format.get(), packet.get()) >= 0)
        {
            const bool audioPacket = packet->stream_index == streamIndex;

            if(audioPacket) avcodec_send_packet(codec.get(), packet.get());

            av_packet_unref(packet.get());

            if(!audioPacket) continue;

            while(avcodec_receive_frame(codec.get(), frame.get()) == 0)
            {
                convertFrame(resampler.get(), *frame, codec->sample_rate, sampleRate, output);
                av_frame_unref(frame.get());
            }
        }

        flushResampler(resampler.get(), output);
        return output;
    }
}
