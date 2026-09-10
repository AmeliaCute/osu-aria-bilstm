#include <model/LegacyWeights.hpp>
#include <osu/Beatmap.hpp>
#include <osu/OszArchive.hpp>
#include <tests/SyntheticPack.hpp>
#include <train/Checkpoint.hpp>

#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <infer/Generator.hpp>
#include <iostream>
#include <numbers>

namespace
{
    using namespace osubilstm;
    constexpr int WAV_RATE = 22050;
    constexpr double WAV_SECONDS = 40.0;
    constexpr double CLICK_BPM = 120.0;
    constexpr double CLICK_MS = 30.0;

    void writeU32(std::ofstream& file, uint32_t value)
    {
        file.write(reinterpret_cast<const char*>(&value), 4);
    }

    void writeU16(std::ofstream& file, uint16_t value)
    {
        file.write(reinterpret_cast<const char*>(&value), 2);
    }

    std::filesystem::path writeClickTrack(const std::filesystem::path& directory)
    {
        const std::filesystem::path path = directory / "clicks.wav";
        const auto samples = static_cast<uint32_t>(WAV_SECONDS * WAV_RATE);
        std::ofstream file(path, std::ios::binary);
        file.write("RIFF", 4);
        writeU32(file, 36 + 2 * samples);
        file.write("WAVEfmt ", 8);
        writeU32(file, 16);
        writeU16(file, 1);
        writeU16(file, 1);
        writeU32(file, WAV_RATE);
        writeU32(file, 2 * WAV_RATE);
        writeU16(file, 2);
        writeU16(file, 16);
        file.write("data", 4);
        writeU32(file, 2 * samples);

        for(uint32_t i = 0; i < samples; ++i)
        {
            const double timeMs = 1000.0 * i / WAV_RATE;
            const double sinceClick = std::fmod(timeMs, 60000.0 / CLICK_BPM);
            const double click = sinceClick < CLICK_MS ? std::sin(2.0 * std::numbers::pi * 1000.0 * timeMs / 1000.0) * std::exp(-sinceClick / 8.0) : 0.0;
            const double pad = 0.05 * std::sin(2.0 * std::numbers::pi * 220.0 * timeMs / 1000.0);
            writeU16(file, static_cast<uint16_t>(static_cast<int16_t>(std::lround(12000.0 * (click + pad)))));
        }

        return path;
    }

    std::filesystem::path writeUntrainedCheckpoint(const std::filesystem::path& directory)
    {
        const model::ModelShape shape = model::FullModelShape();
        const model::ParameterLayout layout(shape);
        train::Checkpoint checkpoint;
        checkpoint.Shape = shape;
        checkpoint.Parameters = model::ImportLegacy(model::InitialRhythmModel(shape, 3), layout);
        model::InitializeFullHead(layout, 3, checkpoint.Parameters);
        checkpoint.FirstMoment.assign(layout.Count(), 0.0f);
        checkpoint.SecondMoment.assign(layout.Count(), 0.0f);
        const std::filesystem::path path = directory / "untrained.ckpt";
        train::SaveCheckpoint(path, checkpoint);
        return path;
    }

    double objectEnd(const osu::Beatmap& map, const osu::HitObject& object)
    {
        if(object.Type == osu::HitType::Spinner) return object.EndTimeMs;
        if(object.Type != osu::HitType::Slider) return object.TimeMs;

        double beatMs = 500.0;

        for(const osu::TimingPoint& point : map.TimingPoints)
        {
            if(point.OffsetMs <= object.TimeMs && point.Uninherited) beatMs = point.BeatLength;
        }

        return object.TimeMs + object.Length * object.Slides / (map.SliderMultiplier * 100.0 * map.SliderVelocityAt(object.TimeMs)) * beatMs;
    }

    int layoutErrors(const osu::Beatmap& map)
    {
        int errors = 0;
        auto outside = [](double x, double y) {
            return x < 0.0 || x > config::OSU_X_MAX || y < 0.0 || y > config::OSU_Y_MAX;
        };

        for(size_t i = 0; i < map.HitObjects.size(); ++i)
        {
            const osu::HitObject& object = map.HitObjects[i];
            errors += outside(object.X, object.Y) ? 1 : 0;

            for(const osu::ControlPoint& point : object.ControlPoints) errors += outside(point.X, point.Y) ? 1 : 0;

            if(i + 1 < map.HitObjects.size()) errors += objectEnd(map, object) < map.HitObjects[i + 1].TimeMs ? 0 : 1;
        }

        return errors;
    }

    void checkRun(const std::filesystem::path& scratch, const std::filesystem::path& pack, const std::filesystem::path& checkpoint, const std::filesystem::path& audio, std::optional<double> bpm, tests::Checker& checker)
    {
        infer::GenerateOptions options;
        options.AudioPath = audio;
        options.CheckpointPath = checkpoint;
        options.PackDirectory = pack;
        options.OutputDirectory = scratch / (bpm ? "fixed" : "detected");
        options.Stars = tests::SYNTHETIC_STARS;
        options.Batch = 8;
        options.ReviewRounds = 1;
        options.Candidates = 3;
        options.Bpm = bpm;
        options.Title = "Clicks";
        const infer::GenerateReport report = infer::Generate(options, [](const std::string& line) { std::cout << line << '\n'; });
        std::ifstream file(report.OsuPath);
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const osu::Beatmap map = osu::ParseBeatmap(text);
        const osu::OszArchive archive(report.OszPath);
        const int objects = report.Circles + report.Sliders + report.Spinners;
        std::cout << std::format("{} objects ({} sliders), {} timing points, layout errors {}\n", map.HitObjects.size(), report.Sliders, map.TimingPoints.size(), layoutErrors(map));
        checker.Expect(objects > 20 && static_cast<int>(map.HitObjects.size()) == objects, "every generated object is written");
        checker.Expect(layoutErrors(map) == 0, "objects inside the playfield and never overlapping in time");
        checker.Expect(!map.TimingPoints.empty() && map.TimingPoints.front().Uninherited && (!bpm || std::abs(map.TimingPoints.front().BeatLength - 60000.0 / *bpm) < 1e-6), "a red line opens the map at the requested BPM");
        checker.Expect(archive.Entries().size() == 2 && archive.Find("clicks.wav"), "the osz holds the song and the map");
    }
}

int main()
{
    tests::Checker checker;
    const std::filesystem::path scratch = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_generate_test";
    std::filesystem::remove_all(scratch);
    std::filesystem::create_directories(scratch);
    const std::filesystem::path pack = tests::WriteSyntheticPack("osubilstm_generate_pack", 4, 1);
    const std::filesystem::path checkpoint = writeUntrainedCheckpoint(scratch);
    const std::filesystem::path audio = writeClickTrack(scratch);
    checkRun(scratch, pack, checkpoint, audio, CLICK_BPM, checker);
    checkRun(scratch, pack, checkpoint, audio, std::nullopt, checker);
    std::filesystem::remove_all(scratch);
    std::filesystem::remove_all(pack);
    return checker.Finish("generate");
}
