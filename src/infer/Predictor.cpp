#include <gpu/Check.hpp>
#include <train/Checkpoint.hpp>

#include <algorithm>
#include <infer/Predictor.hpp>
#include <stdexcept>

namespace osubilstm::infer
{
    namespace
    {
        constexpr size_t BLAS_WORKSPACE_BYTES = 32u << 20;
        constexpr int WINDOW_HOP = config::WINDOW_SIZE / 2;

        template <typename T>
        void uploadInto(gpu::DeviceBuffer<T>& buffer, const std::vector<T>& values)
        {
            if(buffer.Size() < std::max<size_t>(values.size(), 1)) buffer = gpu::DeviceBuffer<T>(std::max<size_t>(values.size(), 1) * 2);
            if(!values.empty()) gpu::ThrowIfFailed(cudaMemcpy(buffer.Data(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload inference section");
        }

        std::vector<uint32_t> songStarts(int frames)
        {
            std::vector<uint32_t> starts;
            const int last = std::max(0, frames - config::WINDOW_SIZE);

            for(int start = 0; start < last; start += WINDOW_HOP) starts.push_back(static_cast<uint32_t>(start));

            starts.push_back(static_cast<uint32_t>(last));
            return starts;
        }
    }

    Predictor::Predictor(const std::filesystem::path& checkpointPath, const Song& song, int batchSize) : batch(batchSize), frames(song.Frames), blas(BLAS_WORKSPACE_BYTES), mfcc(song.Mfcc.size()), music(std::max<size_t>(song.Music.size(), 1)), sets(1), diffs(1), windowTable(static_cast<size_t>(batchSize)), states(static_cast<size_t>(batchSize)), counters(2)
    {
        const train::Checkpoint checkpoint = train::LoadCheckpoint(checkpointPath);
        shape = checkpoint.Shape;

        if(shape.OutputRows < config::OUT_STAGE_B_SIZE) throw std::runtime_error("generation needs a full-model checkpoint (full_best.ckpt)");

        model::ModelOptions options;
        options.Shape = shape;
        options.Loss = kernels::LossMode::Full;
        options.Batch = batch;
        options.Window = config::WINDOW_SIZE;
        options.Dropout = 0.0f;
        bilstm = std::make_unique<model::BiLstmModel>(options, blas);
        bilstm->SetParameters(checkpoint.Parameters);
        const model::ParameterLayout parameterLayout(shape);
        headBias.assign(checkpoint.Parameters.begin() + static_cast<long>(parameterLayout.HeadBias()), checkpoint.Parameters.begin() + static_cast<long>(parameterLayout.HeadBias() + shape.OutputRows));
        inputs = gpu::DeviceBuffer<unsigned char>(static_cast<size_t>(batch) * config::WINDOW_SIZE * shape.InputStride * sizeof(uint16_t));
        gpu::ThrowIfFailed(cudaMemcpy(mfcc.Data(), song.Mfcc.data(), mfcc.Bytes(), cudaMemcpyHostToDevice), "upload song mfcc");

        if(!song.Music.empty()) gpu::ThrowIfFailed(cudaMemcpy(music.Data(), song.Music.data(), song.Music.size() * sizeof(pack::MusicFrame), cudaMemcpyHostToDevice), "upload song music");

        const pack::SetRecord set{0, static_cast<uint32_t>(frames), 0, 1, 0, 0, 0};
        gpu::ThrowIfFailed(cudaMemcpy(sets.Data(), &set, sizeof(set), cudaMemcpyHostToDevice), "upload song set");
        const int initial[2] = {0, batch};
        gpu::ThrowIfFailed(cudaMemcpy(counters.Data(), initial, sizeof(initial), cudaMemcpyHostToDevice), "upload counters");
    }

    kernels::BatchLayout Predictor::layout() const
    {
        kernels::BatchLayout result;
        result.Batch = batch;
        result.Window = config::WINDOW_SIZE;
        result.InputRows = shape.InputRows;
        result.InputStride = shape.InputStride;
        return result;
    }

    kernels::DatasetView Predictor::uploadDiff(const pack::EncodedDiff& diff)
    {
        pack::DiffRecord record = diff.Record;
        record.Set = 0;
        record.FirstEvent = 0;
        record.EventCount = static_cast<uint32_t>(diff.Events.size());
        record.FirstGeometry = 0;
        record.GeometryCount = static_cast<uint32_t>(diff.Geometry.size());
        record.FirstTiming = 0;
        record.TimingCount = static_cast<uint32_t>(diff.Timing.size());
        record.FrameCount = static_cast<uint32_t>(frames);
        gpu::ThrowIfFailed(cudaMemcpy(diffs.Data(), &record, sizeof(record), cudaMemcpyHostToDevice), "upload diff record");
        uploadInto(events, diff.Events);
        uploadInto(geometry, diff.Geometry);
        uploadInto(timing, diff.Timing);
        std::vector<pack::NoteSound> noteSounds = diff.Sounds;
        noteSounds.resize(diff.Events.size());
        uploadInto(sounds, noteSounds);
        uploadInto(infos, std::vector<pack::DiffInfo>{diff.Info});
        kernels::DatasetView view;
        view.Mfcc = mfcc.Data();
        view.Events = events.Data();
        view.Geometry = geometry.Data();
        view.Timing = timing.Data();
        view.Diffs = diffs.Data();
        view.Sets = sets.Data();
        view.Music = music.Data();
        view.Sounds = sounds.Data();
        view.Infos = infos.Data();
        return view;
    }

    void Predictor::runBatch(const kernels::DatasetView& view, const PassMode& mode, std::span<const WindowRequest> requests, std::vector<FrameOutputs>& outputs)
    {
        std::vector<kernels::WindowRef> table(static_cast<size_t>(batch));

        for(int b = 0; b < batch; ++b) table[b] = {0, requests[std::min<size_t>(b, requests.size() - 1)].Start};

        gpu::ThrowIfFailed(cudaMemcpy(windowTable.Data(), table.data(), table.size() * sizeof(kernels::WindowRef), cudaMemcpyHostToDevice), "upload window table");
        kernels::AugmentSettings augment;
        augment.ForceDraft = mode.Draft ? 1 : 0;
        augment.ForceContext = mode.Draft ? 1 : 0;
        augment.ForceTimingHidden = mode.TimingHidden ? 1 : 0;
        augment.ForceKnobsHidden = mode.KnobsHidden && PredictsKnobs() ? 1 : 0;
        augment.ForceHiddenDescriptors = mode.HiddenDescriptors;
        const kernels::StepSource source{windowTable.Data(), counters.Data(), counters.Data() + 1};
        kernels::LaunchWindowSetup(view, source, layout(), augment, states.Data(), stream.Get());
        std::vector<kernels::WindowState> windowStates(static_cast<size_t>(batch));
        gpu::ThrowIfFailed(cudaMemcpyAsync(windowStates.data(), states.Data(), states.Bytes(), cudaMemcpyDeviceToHost, stream.Get()), "download window states");
        stream.Synchronize();

        for(int b = 0; b < batch; ++b)
        {
            const WindowRequest& request = requests[std::min<size_t>(b, requests.size() - 1)];
            windowStates[b].KeepGeometry = request.KeepGeometry;
            windowStates[b].SpanStart = request.SpanStart;
            windowStates[b].SpanEnd = request.SpanEnd;
        }

        gpu::ThrowIfFailed(cudaMemcpyAsync(states.Data(), windowStates.data(), states.Bytes(), cudaMemcpyHostToDevice, stream.Get()), "upload window states");
        kernels::LaunchGather(view, states.Data(), layout(), kernels::Precision::Float16, inputs.Data(), stream.Get());
        bilstm->RecordForward(inputs.Data(), false, stream.Get());
        stream.Synchronize();
        const std::vector<float> logits = bilstm->Logits();
        const int rows = shape.OutputRows;

        for(size_t b = 0; b < requests.size(); ++b)
        {
            FrameOutputs window(config::WINDOW_SIZE, rows);

            for(int t = 0; t < config::WINDOW_SIZE; ++t)
            {
                const float* source = logits.data() + (static_cast<size_t>(t) * batch + b) * rows;
                float* target = window.Row(t);

                for(int r = 0; r < rows; ++r) target[r] = source[r] + headBias[r];
            }

            outputs.push_back(std::move(window));
        }
    }

    std::vector<FrameOutputs> Predictor::RunWindows(const pack::EncodedDiff& diff, const PassMode& mode, std::span<const WindowRequest> windows)
    {
        const kernels::DatasetView view = uploadDiff(diff);
        std::vector<FrameOutputs> outputs;

        for(size_t first = 0; first < windows.size(); first += static_cast<size_t>(batch)) runBatch(view, mode, windows.subspan(first, std::min<size_t>(batch, windows.size() - first)), outputs);

        return outputs;
    }

    FrameOutputs Predictor::RunSong(const pack::EncodedDiff& diff, const PassMode& mode, float keepGeometry)
    {
        FrameOutputs song(frames, shape.OutputRows);
        RunRange(diff, mode, keepGeometry, 0, frames, song);
        return song;
    }

    void Predictor::RunRange(const pack::EncodedDiff& diff, const PassMode& mode, float keepGeometry, int firstFrame, int endFrame, FrameOutputs& song)
    {
        firstFrame = std::clamp(firstFrame, 0, frames);
        endFrame = std::clamp(endFrame, firstFrame, frames);

        if(firstFrame == endFrame) return;

        std::vector<uint32_t> starts = songStarts(frames);
        std::erase_if(starts, [&](uint32_t start) { return static_cast<int>(start) >= endFrame || static_cast<int>(start) + config::WINDOW_SIZE <= firstFrame; });
        std::vector<WindowRequest> requests;

        for(uint32_t start : starts) requests.push_back({start, keepGeometry, 0, 0});

        const std::vector<FrameOutputs> windows = RunWindows(diff, mode, requests);

        for(int t = firstFrame; t < endFrame; ++t)
        {
            size_t best = 0;
            int bestDistance = 1 << 30;

            for(size_t w = 0; w < starts.size(); ++w)
            {
                const int offset = t - static_cast<int>(starts[w]);

                if(offset < 0 || offset >= config::WINDOW_SIZE) continue;

                const int distance = std::abs(offset - config::WINDOW_SIZE / 2);

                if(distance >= bestDistance) continue;

                bestDistance = distance;
                best = w;
            }

            std::copy_n(windows[best].Row(t - static_cast<int>(starts[best])), shape.OutputRows, song.Row(t));
        }
    }
}
