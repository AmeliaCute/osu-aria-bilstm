#include <core/Config.hpp>
#include <kernels/HostMath.hpp>
#include <osu/Beatmap.hpp>
#include <pack/NoteEncoder.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>
#include <string_view>

namespace
{
    constexpr std::string_view MAP = R"(osu file format v14

[General]
AudioFilename: audio.mp3
SampleSet: Soft
Mode: 0

[Metadata]
Creator:tester
Version:Insane
BeatmapID:42

[Difficulty]
HPDrainRate:5
CircleSize:4.2
OverallDifficulty:8
ApproachRate:9.3
SliderMultiplier:1.8
SliderTickRate:1

[TimingPoints]
1000,500,4,2,0,60,1,0
1000,-50,4,3,0,60,0,1
2003,300,3,1,0,60,1,0
2005,-100,4,1,0,60,0,0

[HitObjects]
256,192,1000,5,0,0:0:0:0:
300,192,1000,1,2,0:0:0:0:
100,100,1500,2,8,B|200:100|200:200,1,280,4|2,1:2|0:0,0:0:0:0:
100,100,1510,1,0,1:0:2:80:
400,300,2500,1,0,0:0:0:0:
)";

    void testParser(osubilstm::tests::Checker& checker, const osubilstm::osu::Beatmap& map)
    {
        checker.Expect(map.AudioFilename == "audio.mp3" && map.Creator == "tester" && map.BeatmapId == 42, "general and metadata fields");
        checker.Expect(map.CircleSize == 4.2 && map.ApproachRate == 9.3 && map.SliderMultiplier == 1.8, "difficulty fields");
        checker.Expect(map.TimingPoints.size() == 4 && !map.TimingPoints[1].Uninherited && map.TimingPoints[1].Kiai(), "timing points");
        checker.Expect(map.HitObjects.size() == 5 && map.HitObjects[2].Type == osubilstm::osu::HitType::Slider, "hit objects");
        checker.Expect(map.HitObjects[2].ControlPoints.size() == 2 && map.HitObjects[2].EdgeSounds.size() == 2 && map.HitObjects[2].EdgeSets.size() == 2, "slider parameters");
        checker.Expect(std::abs(map.SliderVelocityAt(1500) - 2.0) < 1e-12, "slider velocity from the green line");
    }

    void testEvents(osubilstm::tests::Checker& checker, const osubilstm::pack::EncodedDiff& diff)
    {
        using namespace osubilstm::pack;
        checker.Expect(diff.Events.size() == 4, "two objects on frame 86 merge into one event");

        if(diff.Events.size() != 4) return;

        const NoteEvent& merged = diff.Events[0];
        checker.Expect(merged.Frame == 86 && merged.X == 300 && merged.TypeMask == TYPE_CIRCLE_BIT, "merged event keeps the last position");
        checker.Expect((merged.Flags & FLAG_NEW_COMBO) == 0, "merged event keeps the new combo flag of the last object");
        checker.Expect(Additions(merged.Sound) == 1 && NormalSet(merged.Sound) == 2 && AdditionSet(merged.Sound) == 2, "timing point sample set within the 5 ms lenience");

        const NoteEvent& slider = diff.Events[1];
        checker.Expect(slider.Frame == 129 && slider.GeometrySlot == 0, "slider event and geometry slot");
        checker.Expect(Additions(slider.Sound) == 2 && NormalSet(slider.Sound) == 0 && AdditionSet(slider.Sound) == 1, "slider head uses its first edge sound and edge set");

        const SliderGeometry& geometry = diff.Geometry[0];
        checker.Expect(geometry.Ctrl[0] == 100 && geometry.Ctrl[1] == 0 && geometry.Ctrl[6] == 100 && geometry.Ctrl[7] == 100, "control points padded with the end point");
        checker.Expect(geometry.SpanQ == 12743 && geometry.VelocityQ == 2000, "slide duration and velocity");

        checker.Expect(diff.Sounds.size() == diff.Events.size(), "one sound record per event");
        checker.Expect(diff.Sounds[1].Volume == 60 && diff.Sounds[1].SampleIndex == 0 && diff.Sounds[1].BodyAdditions == 4 && diff.Sounds[1].EdgeAdditions == 1, "slider volume from the timing point, body clap, whistle on the tail");
        checker.Expect(diff.Sounds[2].Volume == 80 && diff.Sounds[2].SampleIndex == 2 && diff.Sounds[2].BodyAdditions == 0, "hit sample overrides volume and custom index");
        checker.Expect(diff.Events[1].PrevBack == 1 && diff.Events[2].PrevBack == 2 && diff.Events[0].PrevBack == 0, "previous note respects the 3 frame context lag");
        checker.Expect(diff.Events[2].RefBack == 0 && diff.Events[3].RefBack == 1, "reference movement links");
    }

    void testTiming(osubilstm::tests::Checker& checker, osubilstm::pack::EncodedDiff& diff)
    {
        checker.Expect(diff.Timing.size() == 4 && diff.Timing[3].StateIndex == 0, "red line skipped between two frames never applies (osu-lstm sweep)");

        float rows[osubilstm::config::N_COND];
        osubilstm::kernels::ConditioningRowsHost(diff.Timing.data(), 4, diff.Record, 200, rows);
        checker.Expect(std::abs(rows[6] - 0.48f) < 1e-6f && rows[7] == 0.0f, "bpm row keeps 120 bpm after the skipped red line");
        osubilstm::kernels::ConditioningRowsHost(diff.Timing.data(), 4, diff.Record, 100, rows);
        checker.Expect(rows[7] == 1.0f && std::abs(rows[0] - 0.42f) < 1e-6f && std::abs(rows[1] - 0.93f) < 1e-6f, "kiai and difficulty rows");
    }
}

int main()
{
    osubilstm::tests::Checker checker;
    const osubilstm::osu::Beatmap map = osubilstm::osu::ParseBeatmap(MAP);
    testParser(checker, map);
    osubilstm::pack::EncodedDiff diff = osubilstm::pack::EncodeDiff(map, 400);
    testEvents(checker, diff);
    testTiming(checker, diff);
    return checker.Finish("osu parser and note encoder");
}
