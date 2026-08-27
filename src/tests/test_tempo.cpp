#include <tests/TestSupport.hpp>

#include <cmath>
#include <format>
#include <infer/Rhythm.hpp>
#include <infer/Tempo.hpp>
#include <iostream>

namespace
{
    using namespace osubilstm;
    constexpr int FRAMES = 60 * 86;
    constexpr double SPLIT_MS = 30000.0;

    struct Grid
    {
        double Bpm;
        double OffsetMs;
    };

    int tempoClass(double bpm)
    {
        return static_cast<int>(std::lround(std::log2(bpm / config::TEMPO_MIN_BPM) / std::log2(config::TEMPO_MAX_BPM / config::TEMPO_MIN_BPM) * (config::N_TEMPO_CLASSES - 1)));
    }

    double nearestBeatDistance(double timeMs, const Grid& grid, int stride, int* index)
    {
        const double beatMs = 60000.0 / grid.Bpm * stride;
        const double k = std::round((timeMs - grid.OffsetMs) / beatMs);

        if(index) *index = static_cast<int>(k);

        return std::abs(timeMs - (grid.OffsetMs + k * beatMs));
    }

    infer::FrameOutputs makeOutputs(const Grid& first, const Grid& second)
    {
        infer::FrameOutputs outputs(FRAMES, config::OUT_FULL_SIZE);

        for(int t = 0; t < FRAMES; ++t)
        {
            const double timeMs = t * config::FRAME_DT_MS;
            const Grid& grid = timeMs < SPLIT_MS ? first : second;
            float* row = outputs.Row(t);
            const double beat = nearestBeatDistance(timeMs, grid, 1, nullptr);
            const double half = nearestBeatDistance(timeMs, {grid.Bpm * 2.0, grid.OffsetMs}, 1, nullptr);
            row[config::OUT_BEAT] = beat < config::FRAME_DT_MS / 2.0 ? 4.0f : -4.0f;
            row[config::OUT_DOWNBEAT] = nearestBeatDistance(timeMs, grid, 4, nullptr) < config::FRAME_DT_MS / 2.0 ? 4.0f : -4.0f;
            row[config::OUT_TEMPO + tempoClass(grid.Bpm)] = 6.0f;
            row[config::OUT_NOTE] = half < config::FRAME_DT_MS / 2.0 ? 4.0f : -4.0f;
            row[config::OUT_KIAI] = timeMs > 40000.0 && timeMs < 52000.0 ? 4.0f : -4.0f;
        }

        return outputs;
    }
}

int main()
{
    tests::Checker checker;
    const Grid steady{128.0, 237.0};
    const infer::FrameOutputs steadyOutputs = makeOutputs(steady, steady);
    const std::vector<infer::TempoSection> one = infer::DetectTempo(steadyOutputs);
    std::cout << std::format("steady: {} section(s), {:.3f} BPM, offset {:.1f} ms, {}/4\n", one.size(), one.front().Bpm, one.front().OffsetMs, one.front().Meter);
    checker.Expect(one.size() == 1 && std::abs(one.front().Bpm - 128.0) < 0.01, "steady song gives one section at the true BPM");
    checker.Expect(nearestBeatDistance(one.front().OffsetMs, steady, 4, nullptr) < 2.0, "the red line sits on a downbeat");

    const Grid faster{160.0, 30010.0};
    const std::vector<infer::TempoSection> two = infer::DetectTempo(makeOutputs(steady, faster));

    for(const infer::TempoSection& section : two) std::cout << std::format("changing: from {:.0f} ms {:.3f} BPM offset {:.1f}\n", section.StartMs, section.Bpm, section.OffsetMs);

    checker.Expect(two.size() == 2 && std::abs(two[0].Bpm - 128.0) < 0.01 && std::abs(two[1].Bpm - 160.0) < 0.01, "a tempo change gives a second red line at the new BPM");
    checker.Expect(two.size() == 2 && std::abs(two[1].StartMs - SPLIT_MS) < 3000.0 && nearestBeatDistance(two[1].OffsetMs, faster, 4, nullptr) < 2.0, "the second red line starts near the change, on a downbeat");

    const std::vector<infer::TempoSection> fitted = infer::FitTempo(steadyOutputs, 128.0);
    checker.Expect(nearestBeatDistance(fitted.front().OffsetMs, steady, 4, nullptr) < 2.0, "a given BPM gets its offset from the beat activations");

    const std::vector<infer::KiaiRange> kiai = infer::DetectKiai(steadyOutputs, one);
    checker.Expect(kiai.size() == 1 && std::abs(kiai.front().StartMs - 40000.0) < 1000.0 && std::abs(kiai.front().EndMs - 52000.0) < 1000.0, "kiai found and snapped to bars");

    infer::RhythmSettings rhythm;
    rhythm.Density = 2.0;
    const infer::RhythmResult notes = infer::PickNoteTimes(steadyOutputs, one, rhythm);
    int offGrid = 0;

    for(double time : notes.TimesMs) offGrid += nearestBeatDistance(time, {256.0, steady.OffsetMs}, 1, nullptr) > 1.0 ? 1 : 0;

    std::cout << std::format("rhythm: {} notes over {:.0f} active beats, {} off the 1/2 grid\n", notes.TimesMs.size(), notes.ActiveBeats, offGrid);
    checker.Expect(std::abs(static_cast<double>(notes.TimesMs.size()) - 2.0 * notes.ActiveBeats) < 0.05 * notes.ActiveBeats && offGrid == 0, "notes picked at the requested density and snapped exactly on the grid");
    return checker.Finish("tempo and rhythm");
}
