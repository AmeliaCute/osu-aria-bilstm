#include <model/LegacyWeights.hpp>
#include <osu/Beatmap.hpp>
#include <osu/OszArchive.hpp>
#include <tests/SyntheticPack.hpp>
#include <train/Checkpoint.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <infer/Generator.hpp>
#include <iostream>
#include <numbers>
#include <vector>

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

        const auto firstRed = std::ranges::find_if(map.TimingPoints, &osu::TimingPoint::Uninherited);
        double beatMs = firstRed != map.TimingPoints.end() ? firstRed->BeatLength : 500.0;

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

    osu::Beatmap readMap(const std::filesystem::path& path)
    {
        std::ifstream file(path);
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        return osu::ParseBeatmap(text);
    }

    long objectsBetween(const osu::Beatmap& map, double startMs, double endMs)
    {
        return std::ranges::count_if(map.HitObjects, [&](const osu::HitObject& object) { return object.TimeMs >= startMs && object.TimeMs < endMs; });
    }

    bool kiaiAt(const osu::Beatmap& map, double timeMs)
    {
        bool kiai = false;

        for(const osu::TimingPoint& point : map.TimingPoints)
        {
            if(point.OffsetMs > timeMs) break;

            kiai = point.Kiai();
        }

        return kiai;
    }

    infer::GenerateOptions baseOptions(const std::filesystem::path& scratch, const std::filesystem::path& pack, const std::filesystem::path& checkpoint, const std::filesystem::path& audio, const char* folder)
    {
        infer::GenerateOptions options;
        options.AudioPath = audio;
        options.CheckpointPath = checkpoint;
        options.PackDirectory = pack;
        options.OutputDirectory = scratch / folder;
        options.Stars = tests::SYNTHETIC_STARS;
        options.Batch = 8;
        options.ReviewRounds = 1;
        options.Candidates = 3;
        options.Bpm = CLICK_BPM;
        options.OffsetMs = 0.0;
        options.Title = "Clicks";
        options.Seed = 7;
        return options;
    }

    std::filesystem::path checkSegments(const std::filesystem::path& scratch, const std::filesystem::path& pack, const std::filesystem::path& checkpoint, const std::filesystem::path& audio, tests::Checker& checker)
    {
        infer::GenerateOptions options = baseOptions(scratch, pack, checkpoint, audio, "segments");
        options.Tags = infer::ParseTags("complex sv=1.0, tech=40%");
        options.Segments.push_back(infer::ParseSegment("8s-18s; intense; density=3.5; tags=jumps:0.8"));
        options.Segments.push_back(infer::ParseSegment("0:22-0:32 calm; density=0.4"));
        const infer::GenerateReport report = infer::Generate(options, [](const std::string& line) { std::cout << line << '\n'; });
        const osu::Beatmap map = readMap(report.OsuPath);
        const long dense = objectsBetween(map, 8000.0, 18000.0);
        const long calm = objectsBetween(map, 22000.0, 32000.0);
        std::cout << std::format("segments: {} objects in the intense 10 s, {} in the calm 10 s, layout errors {}\n", dense, calm, layoutErrors(map));
        checker.Expect(layoutErrors(map) == 0, "segmented map stays inside the playfield without overlaps");
        checker.Expect(dense > 2 * calm && calm > 0, "the dense segment holds far more notes than the calm one");
        checker.Expect(kiaiAt(map, 12000.0) && !kiaiAt(map, 27000.0), "intense turns kiai on and calm turns it off");
        return report.OsuPath;
    }

    void checkEdit(const std::filesystem::path& scratch, const std::filesystem::path& pack, const std::filesystem::path& checkpoint, const std::filesystem::path& source, bool keepRhythm, tests::Checker& checker)
    {
        infer::GenerateOptions options = baseOptions(scratch, pack, checkpoint, {}, keepRhythm ? "edit-keep" : "edit-new");
        options.EditPath = source;
        options.AudioPath = source.parent_path() / "clicks.wav";
        options.Bpm.reset();
        options.OffsetMs.reset();
        options.Seed = 11;
        options.KeepRhythm = keepRhythm;
        options.Regenerate = {infer::ParseTimeRange("12s-20s")};
        options.Segments.push_back(infer::ParseSegment("12s-20s; tags=streams=1"));
        const infer::GenerateReport report = infer::Generate(options, [](const std::string& line) { std::cout << line << '\n'; });
        const osu::Beatmap before = readMap(source);
        const osu::Beatmap after = readMap(report.OsuPath);
        auto outside = [](const osu::Beatmap& map) {
            std::vector<std::array<int, 4>> kept;

            for(const osu::HitObject& object : map.HitObjects)
            {
                if(object.TimeMs < 12000 || object.TimeMs >= 20000) kept.push_back({object.TimeMs, object.X, object.Y, static_cast<int>(object.Type)});
            }

            return kept;
        };
        std::vector<int> timesBefore;
        std::vector<int> timesAfter;
        int moved = 0;

        for(const osu::HitObject& object : before.HitObjects) timesBefore.push_back(object.TimeMs);
        for(const osu::HitObject& object : after.HitObjects) timesAfter.push_back(object.TimeMs);

        for(const osu::HitObject& object : after.HitObjects)
        {
            if(object.TimeMs < 12000 || object.TimeMs >= 20000) continue;

            moved += std::ranges::none_of(before.HitObjects, [&](const osu::HitObject& old) { return old.TimeMs == object.TimeMs && old.X == object.X && old.Y == object.Y; }) ? 1 : 0;
        }

        std::cout << std::format("edit ({}): {} objects before, {} after, {} rewritten in the range, layout errors {}\n", keepRhythm ? "same rhythm" : "new rhythm", before.HitObjects.size(), after.HitObjects.size(), moved, layoutErrors(after));
        checker.Expect(outside(before) == outside(after), "notes outside the rewritten range are kept exactly");
        checker.Expect(objectsBetween(after, 12000.0, 20000.0) > 0 && moved > 0, "the range is placed again");
        checker.Expect(layoutErrors(after) == 0, "edited map stays inside the playfield without overlaps");
        checker.Expect(after.TimingPoints.front().Uninherited && std::abs(after.TimingPoints.front().BeatLength - before.TimingPoints.front().BeatLength) < 1e-6, "edited map keeps the map's timing");

        if(keepRhythm) checker.Expect(timesBefore == timesAfter, "keep-rhythm keeps every note time");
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
    const std::filesystem::path segmented = checkSegments(scratch, pack, checkpoint, audio, checker);
    checkEdit(scratch, pack, checkpoint, segmented, false, checker);
    checkEdit(scratch, pack, checkpoint, segmented, true, checker);
    std::filesystem::remove_all(scratch);
    std::filesystem::remove_all(pack);
    return checker.Finish("generate");
}
