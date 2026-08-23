#include <osu/Beatmap.hpp>
#include <osu/BeatmapWriter.hpp>
#include <osu/OszArchive.hpp>
#include <osu/OszWriter.hpp>
#include <tests/TestSupport.hpp>

#include <filesystem>
#include <iostream>

namespace
{
    using namespace osubilstm;

    osu::Beatmap sampleMap()
    {
        osu::Beatmap map;
        map.AudioFilename = "audio.mp3";
        map.Creator = "osu-bilstm";
        map.Version = "AI 5.0*";
        map.CircleSize = 4.2;
        map.ApproachRate = 9.3;
        map.OverallDifficulty = 8.5;
        map.HpDrainRate = 5.0;
        map.SliderMultiplier = 1.8;
        map.TimingPoints = {{237.5, 468.75, 4, 0, 0, 70, true, 0}, {15237.0, -100.0, 4, 0, 0, 70, false, 1}};
        osu::HitObject circle;
        circle.X = 100;
        circle.Y = 80;
        circle.TimeMs = 237;
        circle.NewCombo = true;
        circle.HitSound = 8;
        circle.HitSample = "2:3:1:60:";
        osu::HitObject slider;
        slider.X = 200;
        slider.Y = 150;
        slider.TimeMs = 706;
        slider.Type = osu::HitType::Slider;
        slider.HitSound = 2;
        slider.ControlPoints = {{250, 120}, {300, 150}, {350, 200}, {400, 180}};
        slider.Length = 180.0;
        slider.EdgeSounds = {4, 8};
        slider.EdgeSets = {"1:2", "1:0"};
        slider.HitSample = "1:0:0:0:";
        osu::HitObject spinner;
        spinner.TimeMs = 2112;
        spinner.Type = osu::HitType::Spinner;
        spinner.EndTimeMs = 4000;
        spinner.NewCombo = true;
        map.HitObjects = {circle, slider, spinner};
        return map;
    }

    bool sameObjects(const osu::Beatmap& left, const osu::Beatmap& right)
    {
        if(left.HitObjects.size() != right.HitObjects.size()) return false;

        for(size_t i = 0; i < left.HitObjects.size(); ++i)
        {
            const osu::HitObject& a = left.HitObjects[i];
            const osu::HitObject& b = right.HitObjects[i];
            const bool points = a.ControlPoints.size() == b.ControlPoints.size() && std::equal(a.ControlPoints.begin(), a.ControlPoints.end(), b.ControlPoints.begin(), [](auto p, auto q) { return p.X == q.X && p.Y == q.Y; });

            if(a.X != b.X || a.Y != b.Y || a.TimeMs != b.TimeMs || a.Type != b.Type || a.NewCombo != b.NewCombo || a.HitSound != b.HitSound || a.HitSample != b.HitSample || !points) return false;
            if(a.Type == osu::HitType::Slider && (a.Length != b.Length || a.EdgeSounds != b.EdgeSounds || a.EdgeSets != b.EdgeSets || a.Slides != b.Slides)) return false;
            if(a.Type == osu::HitType::Spinner && a.EndTimeMs != b.EndTimeMs) return false;
        }

        return true;
    }
}

int main()
{
    tests::Checker checker;
    const osu::Beatmap map = sampleMap();
    osu::BeatmapMetadata metadata;
    metadata.Title = "Song";
    metadata.Artist = "Artist";
    const std::string text = osu::FormatBeatmap(map, metadata);
    const osu::Beatmap parsed = osu::ParseBeatmap(text);
    checker.Expect(sameObjects(map, parsed), "hit objects survive write then parse");
    checker.Expect(parsed.TimingPoints.size() == 2 && parsed.TimingPoints[0].OffsetMs == 237.5 && parsed.TimingPoints[0].BeatLength == 468.75 && parsed.TimingPoints[1].Kiai() && !parsed.TimingPoints[1].Uninherited, "timing points survive");
    checker.Expect(parsed.CircleSize == 4.2 && parsed.ApproachRate == 9.3 && parsed.SliderMultiplier == 1.8 && parsed.Version == map.Version && parsed.AudioFilename == "audio.mp3", "difficulty and general fields survive");

    const std::filesystem::path oszPath = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_writer_test.osz";
    const std::vector<std::byte> audio(1000, std::byte{0x5A});
    const std::vector<std::byte> beatmap(reinterpret_cast<const std::byte*>(text.data()), reinterpret_cast<const std::byte*>(text.data()) + text.size());
    const std::vector<osu::OszEntry> entries{{"audio.mp3", audio}, {"Artist - Song (osu-bilstm) [AI 5.0*].osu", beatmap}};
    osu::WriteOsz(oszPath, entries);
    const osu::OszArchive archive(oszPath);
    const osu::ArchiveEntry* osuEntry = archive.Find(osu::ToLower("Artist - Song (osu-bilstm) [AI 5.0*].osu"));
    const osu::ArchiveEntry* audioEntry = archive.Find("audio.mp3");
    checker.Expect(osuEntry && audioEntry && archive.ReadText(*osuEntry) == text && archive.Read(*audioEntry) == audio, "osz archive reads back byte for byte");
    std::filesystem::remove(oszPath);
    return checker.Finish("beatmap writer");
}
