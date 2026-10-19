#include <core/Config.hpp>
#include <osu/SliderPath.hpp>
#include <pack/MapDescriptors.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace osubilstm::pack
{
    namespace
    {
        constexpr double SHORT_GAP_BEATS = 0.6;
        constexpr double STREAM_GAP_BEATS = 0.3;
        constexpr double JUMP_PX = 180.0;
        constexpr double TURN_MIN_PX = 20.0;
        constexpr double SHARP_TURN = 2.0 * std::numbers::pi / 3.0;
        constexpr double FLOW_TURN = std::numbers::pi / 3.0;
        constexpr double PLAYFIELD_SPREAD_PX = 200.0;
        constexpr double SNAP_TOLERANCE_MS = 5.0;
        constexpr double SV_SPREAD_SCALE = 1.5;
        constexpr double SV_LOG_FLOOR = -2.0;
        constexpr double SV_LOG_RANGE = 4.0;
        constexpr double CONTROL_POINT_SCALE = 8.0;
        constexpr double LENGTH_SCALE_PX = 400.0;
        constexpr double COMBO_SCALE = 16.0;
        constexpr double SPINNER_SCALE = 10.0;
        constexpr double TIMING_CHANGE_SCALE = 8.0;
        constexpr double SV_CHANGE_SCALE = 10.0;
        constexpr const char* NAMES[config::N_DESCRIPTORS] = {"density", "sliders", "triplets", "streams", "spacing", "spacing spread", "jumps", "stacks", "sharp angles", "flow", "playfield", "bursts", "offbeat", "fine snap", "repeat sliders", "sv spread", "sv mean", "slider complexity", "slider length", "slider beats", "hitsounds", "combo length", "spinners", "kiai", "timing changes", "sv changes"};
        constexpr const char* TAG_NAMES[config::N_TAGS] = {"tech", "slider tech", "finger control", "aim control", "complex sv", "complex slidershapes", "low sv", "high sv", "jumps", "sharp jumps", "wide jumps", "cross-screen", "streams", "flow aim", "bursts", "spaced streams", "alt", "reading", "overlaps", "geometric", "symmetrical", "clean", "freeform", "progression"};

        class Timeline
        {
            public:
            explicit Timeline(const osu::Beatmap& beatmap) : map(beatmap)
            {
                for(const osu::TimingPoint& point : map.TimingPoints)
                {
                    if(point.Uninherited && point.BeatLength > 0.0) red.push_back(&point);
                }
            }

            const osu::TimingPoint* RedAt(double timeMs) const
            {
                const osu::TimingPoint* active = red.empty() ? nullptr : red.front();

                for(const osu::TimingPoint* point : red)
                {
                    if(point->OffsetMs <= timeMs + 1.0) active = point;
                }

                return active;
            }

            double BeatAt(double timeMs) const
            {
                const osu::TimingPoint* point = RedAt(timeMs);
                return point ? point->BeatLength : 500.0;
            }

            bool OnGrid(double timeMs, int divisor) const
            {
                const osu::TimingPoint* point = RedAt(timeMs);

                if(!point) return true;

                const double step = point->BeatLength / divisor;
                const double position = (timeMs - point->OffsetMs) / step;
                return std::abs(position - std::round(position)) * step <= SNAP_TOLERANCE_MS;
            }

            size_t RedCount() const { return red.size(); }

            private:
            const osu::Beatmap& map;
            std::vector<const osu::TimingPoint*> red;
        };

        double share(double count, double total)
        {
            return total > 0.0 ? count / total : 0.0;
        }

        double percentile(std::vector<double> values, double fraction)
        {
            if(values.empty()) return 0.0;

            std::ranges::sort(values);
            return values[static_cast<size_t>(fraction * static_cast<double>(values.size() - 1))];
        }

        osu::PathPoint exitOf(const osu::HitObject& object)
        {
            if(object.Type == osu::HitType::Spinner) return {config::OSU_X_MAX / 2.0, config::OSU_Y_MAX / 2.0};
            if(object.Type != osu::HitType::Slider || object.Slides % 2 == 0) return {static_cast<double>(object.X), static_cast<double>(object.Y)};

            return osu::EvaluateSliderPath(object).back();
        }

        double turnAngle(const osu::PathPoint& from, const osu::PathPoint& middle, const osu::PathPoint& middleExit, const osu::PathPoint& to)
        {
            const double first = std::atan2(middle.Y - from.Y, middle.X - from.X);
            const double second = std::atan2(to.Y - middleExit.Y, to.X - middleExit.X);
            const double turn = std::abs(std::remainder(second - first, 2.0 * std::numbers::pi));
            return turn;
        }

        void movementDescriptors(const osu::Beatmap& map, const Timeline& timeline, DescriptorValues& values)
        {
            const std::vector<osu::HitObject>& objects = map.HitObjects;
            std::vector<double> moves;
            double jumps = 0.0;
            double stacks = 0.0;
            double sharp = 0.0;
            double flow = 0.0;
            double turns = 0.0;
            double sumX = 0.0;
            double sumY = 0.0;
            double squares = 0.0;

            for(size_t i = 0; i < objects.size(); ++i)
            {
                sumX += objects[i].X;
                sumY += objects[i].Y;
                squares += objects[i].X * objects[i].X + objects[i].Y * objects[i].Y;

                if(i == 0 || objects[i].Type == osu::HitType::Spinner || objects[i - 1].Type == osu::HitType::Spinner) continue;
                if((objects[i].TimeMs - objects[i - 1].TimeMs) / timeline.BeatAt(objects[i].TimeMs) > SHORT_GAP_BEATS) continue;

                const osu::PathPoint exit = exitOf(objects[i - 1]);
                const osu::PathPoint head{static_cast<double>(objects[i].X), static_cast<double>(objects[i].Y)};
                const double distance = std::hypot(head.X - exit.X, head.Y - exit.Y);
                moves.push_back(distance);
                jumps += distance >= JUMP_PX ? 1.0 : 0.0;
                stacks += distance < config::STACK_PX ? 1.0 : 0.0;

                if(i + 1 >= objects.size() || distance < TURN_MIN_PX || objects[i + 1].Type == osu::HitType::Spinner) continue;

                const osu::PathPoint nextHead{static_cast<double>(objects[i + 1].X), static_cast<double>(objects[i + 1].Y)};
                const osu::PathPoint middleExit = exitOf(objects[i]);

                if(std::hypot(nextHead.X - middleExit.X, nextHead.Y - middleExit.Y) < TURN_MIN_PX) continue;

                const double turn = turnAngle(exit, head, middleExit, nextHead);
                sharp += turn >= SHARP_TURN ? 1.0 : 0.0;
                flow += turn <= FLOW_TURN ? 1.0 : 0.0;
                turns += 1.0;
            }

            const double count = std::max<double>(1.0, static_cast<double>(objects.size()));
            const double variance = squares / count - (sumX * sumX + sumY * sumY) / (count * count);
            values[DESC_SPACING_SPREAD] = (percentile(moves, 0.9) - percentile(moves, 0.1)) / LENGTH_SCALE_PX;
            values[DESC_JUMPS] = share(jumps, static_cast<double>(moves.size()));
            values[DESC_STACKS] = share(stacks, static_cast<double>(moves.size()));
            values[DESC_SHARP_ANGLES] = share(sharp, turns);
            values[DESC_FLOW] = share(flow, turns);
            values[DESC_PLAYFIELD] = std::sqrt(std::max(variance, 0.0)) / PLAYFIELD_SPREAD_PX;
        }

        void rhythmDescriptors(const osu::Beatmap& map, const Timeline& timeline, DescriptorValues& values)
        {
            const std::vector<osu::HitObject>& objects = map.HitObjects;
            double burstNotes = 0.0;
            double offbeat = 0.0;
            double fine = 0.0;
            int run = 1;

            for(size_t i = 0; i < objects.size(); ++i)
            {
                offbeat += timeline.OnGrid(objects[i].TimeMs, 2) ? 0.0 : 1.0;
                fine += timeline.OnGrid(objects[i].TimeMs, 4) ? 0.0 : 1.0;
                const bool close = i + 1 < objects.size() && (objects[i + 1].TimeMs - objects[i].TimeMs) / timeline.BeatAt(objects[i].TimeMs) <= STREAM_GAP_BEATS;

                if(close)
                {
                    ++run;
                    continue;
                }

                burstNotes += run >= 3 && run <= 4 ? run : 0;
                run = 1;
            }

            const double count = static_cast<double>(objects.size());
            values[DESC_BURSTS] = share(burstNotes, count);
            values[DESC_OFFBEAT] = share(offbeat, count);
            values[DESC_FINE_SNAP] = share(fine, count);
        }

        void sliderDescriptors(const osu::Beatmap& map, DescriptorValues& values)
        {
            std::vector<double> logVelocities;
            double repeats = 0.0;
            double complexity = 0.0;
            double length = 0.0;
            double beats = 0.0;

            for(const osu::HitObject& object : map.HitObjects)
            {
                if(object.Type != osu::HitType::Slider) continue;

                const double velocity = map.SliderVelocityAt(object.TimeMs);
                logVelocities.push_back(std::log2(velocity));
                repeats += object.Slides >= 2 ? 1.0 : 0.0;
                complexity += std::min(1.0, (static_cast<double>(object.ControlPoints.size()) - 1.0) / CONTROL_POINT_SCALE);
                length += std::min(1.0, object.Length / LENGTH_SCALE_PX);
                beats += std::min(1.0, object.Length * object.Slides / (map.SliderMultiplier * 100.0 * velocity) / config::SLIDER_BEATS_MAX);
            }

            const double count = static_cast<double>(logVelocities.size());

            if(count == 0.0) return;

            double mean = 0.0;
            double squares = 0.0;

            for(double value : logVelocities)
            {
                mean += value / count;
                squares += value * value / count;
            }

            values[DESC_REPEAT_SLIDERS] = repeats / count;
            values[DESC_SV_SPREAD] = std::sqrt(std::max(squares - mean * mean, 0.0)) / SV_SPREAD_SCALE;
            values[DESC_SV_MEAN] = (mean - SV_LOG_FLOOR) / SV_LOG_RANGE;
            values[DESC_SLIDER_COMPLEXITY] = complexity / count;
            values[DESC_SLIDER_LENGTH] = length / count;
            values[DESC_SLIDER_BEATS] = beats / count;
        }

        double kiaiShare(const osu::Beatmap& map)
        {
            if(map.HitObjects.size() < 2) return 0.0;

            const double first = map.HitObjects.front().TimeMs;
            const double last = map.HitObjects.back().TimeMs;
            double kiai = 0.0;

            for(size_t i = 0; i < map.TimingPoints.size(); ++i)
            {
                if(!map.TimingPoints[i].Kiai()) continue;

                const double start = std::max(first, map.TimingPoints[i].OffsetMs);
                const double end = std::min(last, i + 1 < map.TimingPoints.size() ? map.TimingPoints[i + 1].OffsetMs : last);
                kiai += std::max(0.0, end - start);
            }

            return share(kiai, last - first);
        }

        void metaDescriptors(const osu::Beatmap& map, const Timeline& timeline, DescriptorValues& values)
        {
            const double count = static_cast<double>(map.HitObjects.size());
            double hitsounds = 0.0;
            double combos = 0.0;
            double spinners = 0.0;
            double velocityChanges = 0.0;
            double previousVelocity = 1.0;

            for(const osu::HitObject& object : map.HitObjects)
            {
                const bool edges = std::ranges::any_of(object.EdgeSounds, [](int sound) { return (sound & 14) != 0; });
                hitsounds += (object.HitSound & 14) != 0 || edges ? 1.0 : 0.0;
                combos += object.NewCombo ? 1.0 : 0.0;
                spinners += object.Type == osu::HitType::Spinner ? 1.0 : 0.0;
            }

            for(const osu::TimingPoint& point : map.TimingPoints)
            {
                if(point.Uninherited) continue;

                velocityChanges += std::abs(point.VelocityMultiplier() - previousVelocity) > 0.01 ? 1.0 : 0.0;
                previousVelocity = point.VelocityMultiplier();
            }

            values[DESC_HITSOUNDS] = share(hitsounds, count);
            values[DESC_COMBO_LENGTH] = share(count, std::max(1.0, combos)) / COMBO_SCALE;
            values[DESC_SPINNERS] = share(spinners, count) * SPINNER_SCALE;
            values[DESC_KIAI] = kiaiShare(map);
            values[DESC_TIMING_CHANGES] = (static_cast<double>(timeline.RedCount()) - 1.0) / TIMING_CHANGE_SCALE;
            values[DESC_SV_CHANGES] = share(velocityChanges, count) * SV_CHANGE_SCALE;
        }
    }

    DescriptorValues DescribeMap(const osu::Beatmap& map, const DiffRecord& record)
    {
        DescriptorValues values{};
        values[DESC_DENSITY] = record.Density / config::DENSITY_MAX;
        values[DESC_SLIDERS] = record.Style[config::STYLE_SLIDERS];
        values[DESC_TRIPLETS] = record.Style[config::STYLE_TRIPLETS];
        values[DESC_STREAMS] = record.Style[config::STYLE_STREAMS];
        values[DESC_SPACING] = record.Style[config::STYLE_SPACING];

        if(map.HitObjects.size() < 2) return values;

        const Timeline timeline(map);
        movementDescriptors(map, timeline, values);
        rhythmDescriptors(map, timeline, values);
        sliderDescriptors(map, values);
        metaDescriptors(map, timeline, values);

        for(double& value : values) value = std::clamp(value, 0.0, 1.0);

        return values;
    }

    DiffInfo QuantizeInfo(const DescriptorValues& descriptors, const std::vector<TagVote>& votes)
    {
        DiffInfo info{};

        for(int k = 0; k < config::N_DESCRIPTORS; ++k) info.Descriptors[k] = static_cast<uint8_t>(std::lround(std::clamp(descriptors[k], 0.0, 1.0) * 255.0));

        ApplyTagVotes(info, votes);
        return info;
    }

    void ApplyTagVotes(DiffInfo& info, const std::vector<TagVote>& votes)
    {
        int strongest = 0;

        for(const TagVote& vote : votes) strongest = std::max(strongest, vote.Count);

        info.TagsKnown = strongest > 0 ? 1 : 0;
        std::fill(std::begin(info.Tags), std::end(info.Tags), uint8_t{0});

        if(strongest == 0) return;

        for(const TagVote& vote : votes)
        {
            const auto found = std::ranges::find(config::TAG_IDS, vote.TagId);

            if(found != std::end(config::TAG_IDS)) info.Tags[found - std::begin(config::TAG_IDS)] = static_cast<uint8_t>(std::lround(255.0 * vote.Count / strongest));
        }
    }

    double DescriptorValue(const DiffInfo& info, int descriptor)
    {
        return info.Descriptors[descriptor] / 255.0;
    }

    const char* DescriptorName(int descriptor)
    {
        return NAMES[descriptor];
    }

    const char* TagName(int tagIndex)
    {
        return TAG_NAMES[tagIndex];
    }
}
