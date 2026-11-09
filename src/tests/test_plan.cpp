#include <tests/TestSupport.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <infer/Plan.hpp>
#include <iostream>
#include <stdexcept>

namespace
{
    using namespace osubilstm;

    bool near(double a, double b)
    {
        return std::abs(a - b) < 1e-9;
    }

    template <typename Function>
    bool throws(Function function)
    {
        try
        {
            function();
        }
        catch(const std::invalid_argument& error)
        {
            std::cout << "rejected: " << error.what() << '\n';
            return true;
        }

        return false;
    }

    void checkTimes(tests::Checker& checker)
    {
        checker.Expect(near(infer::ParseTimecode("83500"), 83500.0) && near(infer::ParseTimecode("83500ms"), 83500.0) && near(infer::ParseTimecode("83.5s"), 83500.0), "milliseconds and seconds");
        checker.Expect(near(infer::ParseTimecode("1:23.5"), 83500.0) && near(infer::ParseTimecode("01:23:500"), 83500.0), "m:ss.fff and the osu! editor mm:ss:mmm");
        checker.Expect(throws([] { infer::ParseTimecode("abc"); }) && throws([] { infer::ParseTimeRange("1:20-1:00"); }), "bad times and reversed ranges are rejected");
        const std::vector<infer::TimeRange> ranges = infer::ParseTimeRanges("1:00-1:20, 2:00 - 2:10.5");
        checker.Expect(ranges.size() == 2 && near(ranges[1].StartMs, 120000.0) && near(ranges[1].EndMs, 130500.0), "range lists");
        checker.Expect(infer::FormatTimecode(83500.0) == "1:23.500", "timecode formatting");
    }

    void checkWeights(tests::Checker& checker)
    {
        const infer::WeightMap tags = infer::ParseTags("Complex SV=1.0, tech=40%, jumps, slider tech:0.25, streams=3");
        checker.Expect(tags.size() == 5 && near(tags.at("complex sv"), 1.0) && near(tags.at("tech"), 0.4) && near(tags.at("jumps"), 1.0) && near(tags.at("slider tech"), 0.25) && near(tags.at("streams"), 1.0), "tag strengths: plain, percent, bare, colon, clamped");
        checker.Expect(throws([] { infer::ParseTags("complex svv=1"); }), "unknown tags are rejected");
        const infer::WeightMap descriptors = infer::ParseDescriptors("sv spread=0.6, jumps=40%");
        checker.Expect(descriptors.size() == 2 && near(descriptors.at("sv spread"), 0.6) && near(descriptors.at("jumps"), 0.4), "descriptors");
        checker.Expect(throws([] { infer::ParseDescriptors("spacing"); }) && throws([] { infer::ParseDescriptors("sharpness=1"); }), "descriptors need a known name and a value");
        checker.Expect(near(infer::ParseIntensity("calm"), 0.2) && near(infer::ParseIntensity("Fort"), 0.7) && near(infer::ParseIntensity("90%"), 0.9), "intensity names and numbers");
    }

    void checkSegments(tests::Checker& checker)
    {
        const infer::Segment quick = infer::ParseSegment("0:45 - 1:10 strong");
        checker.Expect(near(quick.Range.StartMs, 45000.0) && near(quick.Range.EndMs, 70000.0) && quick.Intensity && near(*quick.Intensity, 0.7), "quick form: range and intensity");
        const infer::Segment full = infer::ParseSegment("1:00-1:20; intensity=0.9; kiai=off; density=2.5; stars=6; creativity=0.8; tags=complex sv=1, jumps:0.5; describe=spacing=0.7");
        checker.Expect(full.Kiai && !*full.Kiai && full.Density && near(*full.Density, 2.5) && full.Stars && near(*full.Stars, 6.0) && full.Creativity && near(*full.Creativity, 0.8), "segment scalars");
        checker.Expect(full.Tags.size() == 2 && near(full.Tags.at("jumps"), 0.5) && full.Descriptors.size() == 1 && near(full.Descriptors.at("spacing"), 0.7), "segment tags and descriptors");
        checker.Expect(throws([] { infer::ParseSegment("1:00-1:20; colour=red"); }) && throws([] { infer::ParseSegment("strong"); }), "unknown fields and missing ranges are rejected");
    }

    void checkPlan(tests::Checker& checker)
    {
        const std::filesystem::path path = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_plan_test.json";
        std::ofstream(path) << R"({
            "tags": {"complex sv": 1.0, "tech": "40%"},
            "describe": "sv spread=0.6",
            "segments": [
                {"start": "0:30", "end": 45000, "intensity": "intense", "tags": "jumps=0.8", "describe": {"spacing": 0.7}, "kiai": true},
                {"range": "1:00-1:20", "intensity": 0.3, "density": 1.2},
                "2:00-2:10; calm"
            ],
            "regenerate": ["1:00-1:05", {"start": 70000, "end": "1:15"}]
        })";
        const infer::Plan plan = infer::LoadPlan(path);
        std::filesystem::remove(path);
        checker.Expect(plan.Tags.size() == 2 && near(plan.Tags.at("tech"), 0.4) && near(plan.Descriptors.at("sv spread"), 0.6), "plan-wide tags and descriptors");
        checker.Expect(plan.Segments.size() == 3 && near(plan.Segments[0].Range.EndMs, 45000.0) && plan.Segments[0].Kiai && *plan.Segments[0].Kiai && near(plan.Segments[0].Descriptors.at("spacing"), 0.7), "object segments");
        checker.Expect(near(*plan.Segments[1].Density, 1.2) && near(*plan.Segments[2].Intensity, 0.2), "range and string segments");
        checker.Expect(plan.Regenerate.size() == 2 && near(plan.Regenerate[1].EndMs, 75000.0), "regenerate ranges");
    }
}

int main()
{
    tests::Checker checker;
    checkTimes(checker);
    checkWeights(checker);
    checkSegments(checker);
    checkPlan(checker);
    return checker.Finish("plan");
}
