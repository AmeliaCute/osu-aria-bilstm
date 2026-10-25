#include <osu/Beatmap.hpp>
#include <osu/SliderPath.hpp>
#include <pack/MapDescriptors.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/ShapeClusters.hpp>
#include <tests/TestSupport.hpp>

#include <algorithm>
#include <cmath>
#include <fetch/Tags.hpp>
#include <format>
#include <iostream>
#include <numbers>
#include <random>
#include <string>

namespace
{
    using namespace osubilstm;
    constexpr double BEAT_MS = 500.0;

    osu::HitObject slider(char curve, std::vector<osu::ControlPoint> points, double length)
    {
        osu::HitObject object;
        object.X = 0;
        object.Y = 0;
        object.Type = osu::HitType::Slider;
        object.Curve = curve;
        object.ControlPoints = std::move(points);
        object.Length = length;
        return object;
    }

    bool near(const osu::PathPoint& point, double x, double y, double tolerance)
    {
        return std::hypot(point.X - x, point.Y - y) <= tolerance;
    }

    void checkPaths(tests::Checker& checker)
    {
        const auto linear = osu::EvaluateSliderPath(slider('L', {{100, 0}}, 100.0));
        const auto extended = osu::EvaluateSliderPath(slider('L', {{100, 0}}, 150.0));
        const auto circle = osu::EvaluateSliderPath(slider('P', {{50, 50}, {100, 0}}, 50.0 * std::numbers::pi));
        const auto anchored = osu::EvaluateSliderPath(slider('B', {{50, 0}, {50, 0}, {50, 50}}, 100.0));
        const auto truncated = osu::EvaluateSliderPath(slider('B', {{50, 0}, {50, 0}, {50, 50}}, 60.0));
        std::cout << std::format("circle length {:.2f}, end ({:.1f}, {:.1f}); anchored end ({:.1f}, {:.1f})\n", osu::PathLength(circle), circle.back().X, circle.back().Y, anchored.back().X, anchored.back().Y);
        checker.Expect(near(linear.back(), 100, 0, 0.01) && near(extended.back(), 150, 0, 0.01), "linear sliders follow and extend their segment");
        checker.Expect(std::abs(osu::PathLength(circle) - 50.0 * std::numbers::pi) < 0.5 && near(circle.back(), 100, 0, 1.0) && near(circle[circle.size() / 2], 50, 50, 3.0), "perfect circle sliders follow the arc");
        checker.Expect(near(anchored.back(), 50, 50, 0.01) && near(truncated.back(), 50, 10, 0.01), "red anchors split a bezier into straight pieces and length truncates");
        double rotation = 0.0;
        double scale = 0.0;
        const osu::PathSignature signature = osu::NormalizedSignature(osu::EvaluateSliderPath(slider('L', {{0, 80}}, 80.0)), rotation, scale);
        checker.Expect(std::abs(signature.back() - 0.0f) < 1e-4f && std::abs(signature[2 * osu::PATH_SAMPLES - 2] - 1.0f) < 1e-4f && std::abs(rotation - std::numbers::pi / 2.0) < 1e-6 && std::abs(scale - 80.0) < 1e-6, "signatures are rotated and scaled to the unit chord");
    }

    osu::Beatmap timedMap()
    {
        osu::Beatmap map;
        map.SliderMultiplier = 1.4;
        map.TimingPoints = {{0.0, BEAT_MS, 4, 0, 0, 100, true, 0}};
        return map;
    }

    osu::HitObject circleAt(int x, int y, double timeMs, bool newCombo)
    {
        osu::HitObject object;
        object.X = x;
        object.Y = y;
        object.TimeMs = static_cast<int>(std::lround(timeMs));
        object.NewCombo = newCombo;
        return object;
    }

    pack::DescriptorValues describe(const osu::Beatmap& map)
    {
        const pack::EncodedDiff diff = pack::EncodeDiff(map, 60 * 86);
        return pack::DescribeMap(map, diff.Record);
    }

    void checkDescriptors(tests::Checker& checker)
    {
        osu::Beatmap jumps = timedMap();

        for(int i = 0; i < 64; ++i) jumps.HitObjects.push_back(circleAt(i % 2 ? 450 : 50, i % 2 ? 330 : 50, 1000 + i * BEAT_MS / 2, i % 4 == 0));

        osu::Beatmap streams = timedMap();

        for(int i = 0; i < 64; ++i) streams.HitObjects.push_back(circleAt(200 + (i % 16) * 6, 200, 1000 + i * BEAT_MS / 4 + (i / 16) * BEAT_MS, i % 16 == 0));

        osu::Beatmap sliders = timedMap();

        for(int i = 0; i < 16; ++i)
        {
            sliders.TimingPoints.push_back({1000.0 + i * 2 * BEAT_MS, i % 2 ? -50.0 : -200.0, 4, 0, 0, 100, false, 0});
            osu::HitObject object = slider('B', {{180, 100}, {180, 100}, {180, 260}}, 140.0);
            object.X = 100;
            object.Y = 100;
            object.TimeMs = 1000 + i * 2 * static_cast<int>(BEAT_MS);
            object.Slides = 2;
            sliders.HitObjects.push_back(object);
        }

        const pack::DescriptorValues jump = describe(jumps);
        const pack::DescriptorValues stream = describe(streams);
        const pack::DescriptorValues art = describe(sliders);

        for(int k = 0; k < config::N_DESCRIPTORS; ++k) std::cout << std::format("{:>18}: jumps {:.2f}  streams {:.2f}  sliders {:.2f}\n", pack::DescriptorName(k), jump[k], stream[k], art[k]);

        checker.Expect(jump[pack::DESC_JUMPS] > 0.95 && jump[pack::DESC_SHARP_ANGLES] > 0.95 && jump[pack::DESC_SPACING] > 0.9 && jump[pack::DESC_PLAYFIELD] > 0.9, "a back-and-forth jump map reads as jumps, sharp angles, wide playfield");
        checker.Expect(stream[pack::DESC_STREAMS] > 0.9 && stream[pack::DESC_JUMPS] < 0.05 && stream[pack::DESC_OFFBEAT] > 0.4 && stream[pack::DESC_FINE_SNAP] < 0.05, "a stream map reads as streams on the 1/4 grid");
        checker.Expect(art[pack::DESC_REPEAT_SLIDERS] > 0.99 && art[pack::DESC_SV_SPREAD] > 0.5 && art[pack::DESC_SV_CHANGES] > 0.9 && art[pack::DESC_SLIDER_COMPLEXITY] > 0.2, "repeating, anchored sliders with changing SV are recognised");
    }

    void checkTags(tests::Checker& checker)
    {
        pack::DiffInfo info{};
        pack::ApplyTagVotes(info, {{15, 5}, {16, 6}, {999, 3}});
        const auto index = [](int id) {
            return std::ranges::find(config::TAG_IDS, id) - std::begin(config::TAG_IDS);
        };
        checker.Expect(info.TagsKnown == 1 && info.Tags[index(16)] == 255 && info.Tags[index(15)] == 213, "tag votes become shares of the strongest tag");
        const fetch::TagTable table = fetch::ParseSetTags(R"({"id":1,"beatmaps":[{"id":10,"top_tag_ids":[{"tag_id":16,"count":6},{"tag_id":42,"count":2}]},{"id":11,"top_tag_ids":[]}]})");
        checker.Expect(table.size() == 1 && table.at(10).size() == 2 && table.at(10)[0] == std::pair<int, int>(16, 6), "set details give per-difficulty tag votes");
    }

    pack::SliderPath pathOf(const osu::HitObject& object)
    {
        pack::SliderPath path{};
        path.Count = static_cast<uint8_t>(object.ControlPoints.size());
        path.Curve = static_cast<uint8_t>(object.Curve);
        path.Length = static_cast<float>(object.Length);
        path.Slides = 1;

        for(size_t k = 0; k < object.ControlPoints.size(); ++k)
        {
            path.Points[2 * k] = static_cast<int16_t>(std::lround(object.ControlPoints[k].X));
            path.Points[2 * k + 1] = static_cast<int16_t>(std::lround(object.ControlPoints[k].Y));
        }

        return path;
    }

    void checkClusters(tests::Checker& checker)
    {
        constexpr int PER_FAMILY = 300;
        std::mt19937 random(5);
        std::uniform_real_distribution<double> angle(0.0, 2.0 * std::numbers::pi);
        std::uniform_real_distribution<double> size(60.0, 250.0);
        std::vector<pack::SliderPath> paths;

        for(int family = 0; family < 3; ++family)
        {
            for(int i = 0; i < PER_FAMILY; ++i)
            {
                const double a = angle(random);
                const double s = size(random);
                auto at = [&](double u, double v) {
                    return osu::ControlPoint{s * (u * std::cos(a) - v * std::sin(a)), s * (u * std::sin(a) + v * std::cos(a))};
                };

                if(family == 0) paths.push_back(pathOf(slider('L', {at(1, 0)}, s)));
                if(family == 1) paths.push_back(pathOf(slider('P', {at(0.5, 0.5), at(1, 0)}, s * std::numbers::pi / 2.0)));
                if(family == 2) paths.push_back(pathOf(slider('B', {at(0.33, 0.6), at(0.66, -0.6), at(1, 0)}, s * 1.3)));
            }
        }

        const std::vector<pack::ShapePrototype> prototypes = pack::ClusterShapes(paths, 3, 7);
        int pure = 0;

        for(int family = 0; family < 3; ++family)
        {
            std::vector<int> counts(3, 0);

            for(int i = 0; i < PER_FAMILY; ++i) ++counts[paths[family * PER_FAMILY + i].Shape];

            pure += *std::ranges::max_element(counts) >= PER_FAMILY * 95 / 100 ? 1 : 0;
        }

        std::cout << std::format("shape clusters: {} prototypes, {} pure families, members {} {} {}\n", prototypes.size(), pure, prototypes[0].Members, prototypes[1].Members, prototypes[2].Members);
        checker.Expect(prototypes.size() == 3 && pure == 3, "straight, arc and S sliders fall into their own shape classes whatever their size and angle");
    }
}

int main()
{
    tests::Checker checker;
    checkPaths(checker);
    checkDescriptors(checker);
    checkTags(checker);
    checkClusters(checker);
    return checker.Finish("map information");
}
