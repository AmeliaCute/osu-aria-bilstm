#include <pack/PackReader.hpp>
#include <pack/PackWriter.hpp>

#include <cstring>
#include <filesystem>
#include <random>
#include <tests/TestSupport.hpp>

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

        for(int d = 0; d < diffCount; ++d)
        {
            osubilstm::pack::EncodedDiff diff;
            diff.Record.FrameCount = frames;
            diff.Record.CircleSize = 4.0 + d;
            diff.Creator = "mapper" + std::to_string(d);
            diff.Version = "diff" + std::to_string(d);

            for(uint32_t i = 0; i < 10 + static_cast<uint32_t>(d); ++i) diff.Events.push_back({i * 7, static_cast<int16_t>(i), static_cast<int16_t>(2 * i), 1, 0, 0, 0, osubilstm::pack::NO_GEOMETRY, 0});

            diff.Geometry.push_back({});
            diff.Timing.push_back({100.0 * d, 500.0, 4, 1, 0, 100, 0});
            set.Diffs.push_back(std::move(diff));
        }

        return set;
    }
}

int main()
{
    osubilstm::tests::Checker checker;
    const std::filesystem::path directory = std::filesystem::path(osubilstm::tests::ScratchDirectory()) / "osubilstm_roundtrip";
    std::mt19937 random(7);
    std::vector<osubilstm::pack::EncodedSet> sets;
    sets.push_back(makeSet("1001", 300, 2, random));
    sets.push_back(makeSet("2002", 1234, 3, random));
    osubilstm::pack::MfccStatistics statistics;
    statistics.Mean[3] = 1.5;
    statistics.StdDev.fill(2.0);

    {
        osubilstm::pack::PackWriter writer(directory, statistics);

        for(const auto& set : sets) writer.Append(set);

        writer.Finish({}, 5);
    }

    const osubilstm::pack::PackReader reader(directory);
    checker.Expect(reader.Index().SetCount == 2 && reader.Index().DiffCount == 5 && reader.Index().DroppedDiffs == 5, "index counts");
    checker.Expect(reader.Index().TotalFrames == 1534 && reader.Header().MfccBytes == 1534 * 64, "frame totals");
    checker.Expect(reader.Statistics().Mean[3] == 1.5 && reader.Statistics().StdDev[10] == 2.0, "statistics");
    checker.Expect(reader.Header().EventsOffset % 4096 == 0 && reader.Header().TimingOffset % 4096 == 0, "sections are page aligned");

    for(size_t s = 0; s < sets.size(); ++s)
    {
        const auto& record = reader.Sets()[s];
        const auto codes = reader.SetMfcc(record);
        checker.Expect(reader.String(record.Name) == sets[s].Name && record.FrameCount == sets[s].FrameCount, "set record");
        checker.Expect(std::memcmp(codes.data(), sets[s].Mfcc.data(), codes.size()) == 0, "mfcc bytes");

        for(uint32_t d = 0; d < record.DiffCount; ++d)
        {
            const auto& diff = reader.Diffs()[record.FirstDiff + d];
            const auto& expected = sets[s].Diffs[d];
            checker.Expect(diff.Set == s && diff.EventCount == expected.Events.size() && diff.CircleSize == expected.Record.CircleSize, "diff record");
            checker.Expect(reader.String(diff.Creator) == expected.Creator && reader.String(diff.Version) == expected.Version, "diff strings");
            checker.Expect(std::memcmp(&reader.Events()[diff.FirstEvent], expected.Events.data(), expected.Events.size() * sizeof(osubilstm::pack::NoteEvent)) == 0, "events");
            checker.Expect(reader.Timing()[diff.FirstTiming].OffsetMs == expected.Timing[0].OffsetMs, "timing");
        }
    }

    std::filesystem::remove_all(directory);
    return checker.Finish("pack round trip");
}
