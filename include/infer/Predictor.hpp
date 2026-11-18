#pragma once

#include <gpu/BlasLt.hpp>
#include <gpu/DeviceBuffer.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Batch.hpp>
#include <model/BiLstmModel.hpp>
#include <pack/NoteEncoder.hpp>

#include <cstdint>
#include <filesystem>
#include <infer/Song.hpp>
#include <memory>
#include <span>
#include <vector>

namespace osubilstm::infer
{
    struct WindowRequest
    {
        uint32_t Start = 0;
        float KeepGeometry = 0.0f;
        uint32_t SpanStart = 0;
        uint32_t SpanEnd = 0;
    };

    struct PassMode
    {
        bool TimingHidden = false;
        bool Draft = false;
        bool KnobsHidden = false;
        uint32_t HiddenDescriptors = 0;
    };

    class FrameOutputs
    {
        public:
        FrameOutputs(int frames, int rows) : frames(frames), rows(rows), values(static_cast<size_t>(frames) * rows, 0.0f) {}

        const float* Row(int frame) const { return values.data() + static_cast<size_t>(frame) * rows; }

        float* Row(int frame) { return values.data() + static_cast<size_t>(frame) * rows; }

        float Logit(int frame, int row) const { return Row(frame)[row]; }

        int Frames() const { return frames; }

        int Rows() const { return rows; }

        private:
        int frames;
        int rows;
        std::vector<float> values;
    };

    class Predictor
    {
        public:
        Predictor(const std::filesystem::path& checkpoint, const Song& song, int batch);

        std::vector<FrameOutputs> RunWindows(const pack::EncodedDiff& diff, const PassMode& mode, std::span<const WindowRequest> windows);
        FrameOutputs RunSong(const pack::EncodedDiff& diff, const PassMode& mode, float keepGeometry);
        void RunRange(const pack::EncodedDiff& diff, const PassMode& mode, float keepGeometry, int firstFrame, int endFrame, FrameOutputs& song);

        int Rows() const { return shape.OutputRows; }

        bool PredictsKnobs() const { return shape.OutputRows >= config::OUT_KNOB_STAGE_SIZE; }

        bool PredictsDescriptors() const { return shape.OutputRows >= config::OUT_FULL_SIZE; }

        int Window() const { return config::WINDOW_SIZE; }

        int Frames() const { return frames; }

        private:
        model::ModelShape shape;
        int batch;
        int frames;
        gpu::BlasLt blas;
        gpu::Stream stream;
        std::unique_ptr<model::BiLstmModel> bilstm;
        std::vector<float> headBias;
        gpu::DeviceBuffer<int8_t> mfcc;
        gpu::DeviceBuffer<pack::MusicFrame> music;
        gpu::DeviceBuffer<pack::SetRecord> sets;
        gpu::DeviceBuffer<pack::DiffRecord> diffs;
        gpu::DeviceBuffer<pack::NoteEvent> events;
        gpu::DeviceBuffer<pack::SliderGeometry> geometry;
        gpu::DeviceBuffer<pack::TimingRecord> timing;
        gpu::DeviceBuffer<pack::NoteSound> sounds;
        gpu::DeviceBuffer<pack::DiffInfo> infos;
        gpu::DeviceBuffer<kernels::WindowRef> windowTable;
        gpu::DeviceBuffer<kernels::WindowState> states;
        gpu::DeviceBuffer<unsigned char> inputs;
        gpu::DeviceBuffer<int> counters;

        kernels::BatchLayout layout() const;
        kernels::DatasetView uploadDiff(const pack::EncodedDiff& diff);
        void runBatch(const kernels::DatasetView& view, const PassMode& mode, std::span<const WindowRequest> requests, std::vector<FrameOutputs>& outputs);
    };
}
