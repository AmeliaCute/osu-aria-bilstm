#include <core/Config.hpp>
#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <osu/Beatmap.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/PackReader.hpp>
#include <pack/PackWriter.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>

namespace
{
    using namespace osubilstm;
    constexpr int FRAMES = 4000;
    constexpr int BATCH = 4;
    constexpr double BEAT_MS = 500.0;
    constexpr double KIAI_MS = 10000.0;
    constexpr float STARS = 4.2f;
    constexpr uint32_t STARTS[BATCH] = {0, 600, 1200, 2976};

    std::string makeMap()
    {
        std::string text = "osu file format v14\n\n[General]\nAudioFilename: audio.mp3\nMode: 0\n\n[Difficulty]\nSliderMultiplier:1.4\n\n[TimingPoints]\n0,500,4,1,0,70,1,0\n10000,-100,4,2,0,70,0,1\n\n[HitObjects]\n";

        for(int beat = 0; beat * BEAT_MS < FRAMES * config::FRAME_DT_MS; ++beat) text += std::format("256,192,{},1,{},0:0:0:{}:\n", static_cast<int>(beat * BEAT_MS), beat % 2 == 0 ? 8 : 0, beat % 3 == 0 ? 80 : 0);

        return text;
    }

    std::filesystem::path writeSyntheticPack()
    {
        const std::filesystem::path directory = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_frame_targets";
        pack::EncodedSet set;
        set.Name = "1";
        set.FrameCount = FRAMES;
        set.Mfcc.assign(static_cast<size_t>(FRAMES) * config::N_MFCC, 0);
        set.Music.resize(FRAMES);

        for(int t = 0; t < FRAMES; ++t) set.Music[t] = {static_cast<int8_t>(t % 100 - 50), static_cast<uint8_t>(t % 256), 10, 20, 30, 40, 50, 60};

        pack::EncodedDiff diff = pack::EncodeDiff(osu::ParseBeatmap(makeMap()), FRAMES);
        diff.Record.StarRating = STARS;
        set.Diffs.push_back(std::move(diff));
        pack::PackWriter writer(directory, pack::MfccStatistics{});
        writer.Append(set);
        writer.Finish({}, 0);
        return directory;
    }

    bool nearBeat(double timeMs, double periodMs)
    {
        const double phase = std::fmod(timeMs / periodMs, 1.0);
        return std::min(phase, 1.0 - phase) * periodMs < config::FRAME_DT_MS / 2.0;
    }
}

int main()
{
    tests::Checker checker;
    const std::filesystem::path directory = writeSyntheticPack();
    const pack::PackReader pack(directory);
    const data::DeviceDataset dataset(pack, directory, data::Residency::Device, 0);
    kernels::BatchLayout layout;
    layout.Batch = BATCH;
    layout.InputRows = config::FULL_INPUT_SIZE;
    layout.InputStride = config::AlignUp(config::FULL_INPUT_SIZE, config::INPUT_ALIGNMENT);
    data::BatchAssembler assembler(dataset, layout, kernels::Precision::Float32, BATCH);
    std::vector<kernels::WindowRef> windows;

    for(uint32_t start : STARTS) windows.push_back({0, start});

    gpu::Stream stream;
    assembler.SetWindows(windows, stream.Get());
    gpu::DeviceBuffer<int> step(1);
    gpu::ThrowIfFailed(cudaMemset(step.Data(), 0, sizeof(int)), "step");
    assembler.Record(step.Data(), kernels::AugmentSettings{}, stream.Get());
    stream.Synchronize();
    std::vector<kernels::FrameTarget> targets(static_cast<size_t>(BATCH) * layout.Window);
    std::vector<float> inputs(static_cast<size_t>(BATCH) * layout.Window * layout.InputStride);
    gpu::ThrowIfFailed(cudaMemcpy(targets.data(), assembler.Targets(), targets.size() * sizeof(kernels::FrameTarget), cudaMemcpyDeviceToHost), "targets");
    gpu::ThrowIfFailed(cudaMemcpy(inputs.data(), assembler.Inputs(), inputs.size() * sizeof(float), cudaMemcpyDeviceToHost), "inputs");
    const int expectedTempo = static_cast<int>(std::lround(std::log2(120.0 / config::TEMPO_MIN_BPM) / std::log2(config::TEMPO_MAX_BPM / config::TEMPO_MIN_BPM) * (config::N_TEMPO_CLASSES - 1)));
    int beatErrors = 0;
    int downbeatErrors = 0;
    int kiaiErrors = 0;
    int otherErrors = 0;
    int beats = 0;
    int notes = 0;

    for(int b = 0; b < BATCH; ++b)
    {
        for(int t = 0; t < layout.Window; ++t)
        {
            const kernels::FrameTarget& target = targets[static_cast<size_t>(b) * layout.Window + t];
            const int frame = static_cast<int>(STARTS[b]) + t;
            const double timeMs = frame * config::FRAME_DT_MS;
            const float* column = inputs.data() + (static_cast<size_t>(t) * BATCH + b) * layout.InputStride;
            const pack::MusicFrame& music = pack.Music()[frame];
            beats += (target.FrameFlags & kernels::FRAME_BEAT) ? 1 : 0;
            beatErrors += ((target.FrameFlags & kernels::FRAME_BEAT) != 0) != nearBeat(timeMs, BEAT_MS) ? 1 : 0;
            downbeatErrors += ((target.FrameFlags & kernels::FRAME_DOWNBEAT) != 0) != nearBeat(timeMs, 4.0 * BEAT_MS) ? 1 : 0;
            kiaiErrors += ((target.FrameFlags & kernels::FRAME_KIAI) != 0) != (timeMs >= KIAI_MS) ? 1 : 0;
            const bool inside = timeMs >= 2.0 * BEAT_MS && timeMs <= FRAMES * config::FRAME_DT_MS - 2.0 * BEAT_MS;
            otherErrors += target.TempoClass != expectedTempo || !(target.FrameFlags & kernels::FRAME_TIMED) || (inside && (target.DensityQ < 32 || target.DensityQ > 40)) ? 1 : 0;
            otherErrors += std::abs(column[config::MUSIC_ROW + 1] - music.Onset / 255.0f) > 1e-6f || std::abs(column[config::MUSIC_ROW + 7] - 60.0f / 255.0f) > 1e-6f ? 1 : 0;
            otherErrors += std::abs(column[config::STAR_ROW] - STARS / 10.0f) > 1e-6f || column[config::STAR_ROW + 1] != 1.0f ? 1 : 0;

            if(!(target.Flags & kernels::TARGET_NOTE)) continue;

            const int beat = static_cast<int>(std::lround(timeMs / BEAT_MS));
            const int volumeClass = beat % 3 == 0 ? 8 : 7;
            ++notes;
            otherErrors += target.VolumeClass != volumeClass || target.BodyAdditions != 0 ? 1 : 0;
        }
    }

    std::cout << std::format("beats {} (errors {}), downbeat errors {}, kiai errors {}, notes {}, other errors {}\n", beats, beatErrors, downbeatErrors, kiaiErrors, notes, otherErrors);
    checker.Expect(beats > 80 && beatErrors == 0 && downbeatErrors == 0, "beat and downbeat targets follow the red line");
    checker.Expect(kiaiErrors == 0, "kiai targets follow the green line");
    checker.Expect(notes > 80 && otherErrors == 0, "tempo class, density, sound targets, music rows and star rows");
    std::filesystem::remove_all(directory);
    return checker.Finish("frame targets");
}
