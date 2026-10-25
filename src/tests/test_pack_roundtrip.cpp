#include <pack/PackBuilder.hpp>
#include <pack/PackReader.hpp>
#include <pack/PackWriter.hpp>
#include <tests/TestSupport.hpp>

#include <cstring>
#include <filesystem>
#include <random>

namespace
{
    osubilstm::pack::EncodedSet makeSet(const std::string& name, uint32_t frames, int diffCount, std::mt19937& random)
    {
        osubilstm::pack::EncodedSet set;
        set.Name = name;
        set.FrameCount = frames;
        set.Mfcc.resize(static_cast<size_t>(frames) * osubilstm::config::N_MFCC);
        std::uniform_int_distribution<int> code(-127, 127);

        for(int8_t& value : set.Mfcc) value = static_cast<int8_t>(code(random));

        set.Music.resize(frames);

        for(osubilstm::pack::MusicFrame& frame : set.Music) frame = {static_cast<int8_t>(code(random)), static_cast<uint8_t>(random() & 255), 1, 2, 3, 4, 5, 6};

        for(int d = 0; d < diffCount; ++d)
        {
            osubilstm::pack::EncodedDiff diff;
            diff.Record.FrameCount = frames;
            diff.Record.CircleSize = 4.0 + d;
            diff.Record.StarRating = 2.5f + static_cast<float>(d);
            diff.Creator = "mapper" + std::to_string(d);
            diff.Version = "diff" + std::to_string(d);

            for(uint32_t i = 0; i < 10 + static_cast<uint32_t>(d); ++i) diff.Events.push_back({i * 7, static_cast<int16_t>(i), static_cast<int16_t>(2 * i), 1, 0, 0, 0, osubilstm::pack::NO_GEOMETRY, 0});

            diff.Sounds.assign(diff.Events.size(), osubilstm::pack::NoteSound{static_cast<uint8_t>(40 + d), static_cast<uint8_t>(d), 4, 1});
            diff.Geometry.push_back({});
            osubilstm::pack::SliderPath path{};
            path.Count = 2;
            path.Curve = 'B';
            path.Length = 120.0f + static_cast<float>(d);
            path.Points[0] = 60;
            path.Points[2] = static_cast<int16_t>(120 + d);
            diff.Paths.push_back(path);
            diff.Info.Descriptors[3] = static_cast<uint8_t>(10 + d);
            diff.Info.Tags[1] = static_cast<uint8_t>(200 + d);
            diff.Info.TagsKnown = 1;
            diff.Timing.push_back({100.0 * d, 500.0, 4, 1, 0, 100, 0});
            set.Diffs.push_back(std::move(diff));
        }

        return set;
    }

    void writePack(const std::filesystem::path& directory, const std::vector<osubilstm::pack::EncodedSet>& sets, const osubilstm::pack::MfccStatistics& statistics, uint32_t dropped)
    {
        osubilstm::pack::PackWriter writer(directory, statistics);

        for(const auto& set : sets) writer.Append(set);

        writer.Finish({}, dropped);
    }

    void checkPack(const std::filesystem::path& directory, const std::vector<osubilstm::pack::EncodedSet>& sets, osubilstm::tests::Checker& checker)
    {
        const osubilstm::pack::PackReader reader(directory);
        checker.Expect(reader.Index().SetCount == 2 && reader.Index().DiffCount == 5 && reader.Index().DroppedDiffs == 5, "index counts");
        checker.Expect(reader.Index().TotalFrames == 1534 && reader.Header().MfccBytes == 1534 * 64, "frame totals");
        checker.Expect(reader.Statistics().Mean[3] == 1.5 && reader.Statistics().StdDev[10] == 2.0, "statistics");
        checker.Expect(reader.Header().EventsOffset % 4096 == 0 && reader.Header().TimingOffset % 4096 == 0, "sections are page aligned");
        checker.Expect(!reader.Prototypes().empty() && reader.Prototypes()[0].Members > 0, "shape prototypes stored");

        for(size_t s = 0; s < sets.size(); ++s)
        {
            const auto& record = reader.Sets()[s];
            const auto codes = reader.SetMfcc(record);
            checker.Expect(reader.String(record.Name) == sets[s].Name && record.FrameCount == sets[s].FrameCount, "set record");
            checker.Expect(std::memcmp(codes.data(), sets[s].Mfcc.data(), codes.size()) == 0, "mfcc bytes");
            checker.Expect(reader.SetMusic(record).size() == record.FrameCount && std::memcmp(reader.SetMusic(record).data(), sets[s].Music.data(), record.FrameCount * sizeof(osubilstm::pack::MusicFrame)) == 0, "music frames");

            for(uint32_t d = 0; d < record.DiffCount; ++d)
            {
                const auto& diff = reader.Diffs()[record.FirstDiff + d];
                const auto& expected = sets[s].Diffs[d];
                checker.Expect(diff.Set == s && diff.EventCount == expected.Events.size() && diff.CircleSize == expected.Record.CircleSize && diff.StarRating == expected.Record.StarRating, "diff record");
                checker.Expect(reader.String(diff.Creator) == expected.Creator && reader.String(diff.Version) == expected.Version, "diff strings");
                checker.Expect(std::memcmp(&reader.Events()[diff.FirstEvent], expected.Events.data(), expected.Events.size() * sizeof(osubilstm::pack::NoteEvent)) == 0, "events");
                checker.Expect(std::memcmp(&reader.Sounds()[diff.FirstEvent], expected.Sounds.data(), expected.Sounds.size() * sizeof(osubilstm::pack::NoteSound)) == 0, "note sounds");
                checker.Expect(reader.Timing()[diff.FirstTiming].OffsetMs == expected.Timing[0].OffsetMs, "timing");
                const auto& info = reader.Infos()[record.FirstDiff + d];
                const auto& path = reader.Paths()[diff.FirstGeometry];
                checker.Expect(info.Descriptors[3] == expected.Info.Descriptors[3] && info.Tags[1] == expected.Info.Tags[1] && info.TagsKnown == 1, "difficulty descriptors and tags");
                checker.Expect(path.Length == expected.Paths[0].Length && path.Points[2] == expected.Paths[0].Points[2] && path.Count == 2, "slider paths");
            }
        }
    }
}

int main()
{
    osubilstm::tests::Checker checker;
    const std::filesystem::path root = std::filesystem::path(osubilstm::tests::ScratchDirectory()) / "osubilstm_roundtrip";
    std::mt19937 random(7);
    std::vector<osubilstm::pack::EncodedSet> sets;
    sets.push_back(makeSet("1001", 300, 2, random));
    sets.push_back(makeSet("2002", 1234, 3, random));
    osubilstm::pack::MfccStatistics statistics;
    statistics.Mean[3] = 1.5;
    statistics.StdDev.fill(2.0);
    writePack(root / "single", sets, statistics, 5);
    checkPack(root / "single", sets, checker);
    writePack(root / "first", {sets[0]}, statistics, 2);
    writePack(root / "second", {sets[1]}, statistics, 3);
    osubilstm::pack::MergePacks({root / "first", root / "second"}, root / "merged", [](size_t, size_t, const std::string&) {});
    checkPack(root / "merged", sets, checker);
    std::filesystem::remove_all(root);
    return checker.Finish("pack round trip and merge");
}
