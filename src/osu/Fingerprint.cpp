#include <core/Hash.hpp>
#include <osu/Fingerprint.hpp>

#include <algorithm>
#include <cmath>

namespace osubilstm::osu
{
    namespace
    {
        constexpr uint64_t MARK_MASK = 7;
        constexpr double CHANCE = 1.0 / static_cast<double>(MARK_MASK + 1);
        constexpr int RADIUS = 3;
        constexpr int STACK_DISTANCE = 3;
        constexpr size_t OFFSET_COUNT = 29;

        struct Offset
        {
            int X = 0;
            int Y = 0;
        };

        constexpr std::array<Offset, OFFSET_COUNT> nearestOffsets()
        {
            std::array<Offset, OFFSET_COUNT> offsets{};
            size_t count = 0;

            for(int distance = 0; distance <= RADIUS * RADIUS; ++distance)
            {
                for(int x = -RADIUS; x <= RADIUS; ++x)
                {
                    for(int y = -RADIUS; y <= RADIUS; ++y)
                    {
                        if(x * x + y * y == distance) offsets[count++] = {x, y};
                    }
                }
            }

            return offsets;
        }

        constexpr std::array<Offset, OFFSET_COUNT> OFFSETS = nearestOffsets();

        uint64_t point(int x, int y)
        {
            return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) | static_cast<uint32_t>(y);
        }

        uint64_t foldedPoint(int x, int y)
        {
            return point(std::min(x, static_cast<int>(config::OSU_X_MAX) - x), std::min(y, static_cast<int>(config::OSU_Y_MAX) - y));
        }

        bool carriesMark(const HitObject& object, int intervalMs, Offset offset, uint64_t key)
        {
            uint64_t hash = SplitMix64(key ^ static_cast<uint32_t>(intervalMs));
            hash = SplitMix64(hash ^ static_cast<uint64_t>(object.Type));
            hash = SplitMix64(hash ^ foldedPoint(object.X + offset.X, object.Y + offset.Y));

            if(object.Type == HitType::Slider)
            {
                hash = SplitMix64(hash ^ point(object.Slides, object.Curve));

                for(const ControlPoint& control : object.ControlPoints) hash = SplitMix64(hash ^ foldedPoint(static_cast<int>(std::lround(control.X)) + offset.X, static_cast<int>(std::lround(control.Y)) + offset.Y));
            }

            return (hash & MARK_MASK) == 0;
        }

        bool stacked(int x, int y, int otherX, int otherY)
        {
            return (x - otherX) * (x - otherX) + (y - otherY) * (y - otherY) < STACK_DISTANCE * STACK_DISTANCE;
        }

        void translate(HitObject& object, Offset offset)
        {
            object.X += offset.X;
            object.Y += offset.Y;

            for(ControlPoint& control : object.ControlPoints) control = {static_cast<double>(std::lround(control.X) + offset.X), static_cast<double>(std::lround(control.Y) + offset.Y)};
        }

        void markObject(HitObject& object, int intervalMs, uint64_t key, const HitObject* anchor)
        {
            for(const Offset offset : OFFSETS)
            {
                const int x = object.X + offset.X;
                const int y = object.Y + offset.Y;

                if(x < 0 || y < 0 || x > config::OSU_X_MAX || y > config::OSU_Y_MAX) continue;
                if(anchor && !stacked(x, y, anchor->X, anchor->Y)) continue;
                if(!carriesMark(object, intervalMs, offset, key)) continue;

                translate(object, offset);
                return;
            }
        }
    }

    uint64_t AudioKey(std::span<const std::byte> audio)
    {
        return SplitMix64(Fnv1a64(reinterpret_cast<const char*>(audio.data()), audio.size()));
    }

    void EmbedFingerprint(Beatmap& map, uint64_t key, const std::function<bool(int)>& generated)
    {
        const HitObject* previous = nullptr;
        int previousX = 0;
        int previousY = 0;

        for(HitObject& object : map.HitObjects)
        {
            const int originalX = object.X;
            const int originalY = object.Y;

            if(object.Type != HitType::Spinner && generated(object.TimeMs)) markObject(object, previous ? object.TimeMs - previous->TimeMs : 0, key, previous && stacked(originalX, originalY, previousX, previousY) ? previous : nullptr);

            previous = &object;
            previousX = originalX;
            previousY = originalY;
        }
    }

    FingerprintReport CheckFingerprint(const Beatmap& map, uint64_t key)
    {
        FingerprintReport report;
        report.Key = key;
        int previousMs = map.HitObjects.empty() ? 0 : map.HitObjects.front().TimeMs;

        for(const HitObject& object : map.HitObjects)
        {
            const int intervalMs = object.TimeMs - previousMs;
            previousMs = object.TimeMs;

            if(object.Type == HitType::Spinner) continue;

            ++report.Checked;

            if(carriesMark(object, intervalMs, {}, key)) ++report.Marked;
            else report.UnmarkedTimesMs.push_back(object.TimeMs);
        }

        if(report.Checked > 0) report.Score = (report.Marked - report.Checked * CHANCE) / std::sqrt(report.Checked * CHANCE * (1.0 - CHANCE));

        return report;
    }
}
