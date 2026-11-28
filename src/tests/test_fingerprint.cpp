#include <core/Hash.hpp>
#include <osu/BeatmapWriter.hpp>
#include <osu/Fingerprint.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>

namespace
{
    using namespace osubilstm;

    constexpr int OBJECTS = 300;
    constexpr uint64_t KEY = 0x9A3F5C71D24E8B06ull;

    osu::Beatmap sampleMap()
    {
        osu::Beatmap map;

        for(int i = 0; i < OBJECTS; ++i)
        {
            const uint64_t random = SplitMix64(static_cast<uint64_t>(i));
            osu::HitObject object;
            object.X = 20 + static_cast<int>(random % 470);
            object.Y = 20 + static_cast<int>((random >> 20) % 340);
            object.TimeMs = 1000 + i * 150;

            if(i % 7 == 3)
            {
                object.Type = osu::HitType::Slider;
                object.ControlPoints = {{object.X + 40.0, object.Y + 10.0}, {object.X + 80.0, object.Y - 10.0}};
            }

            if(i % 50 == 49)
            {
                object.Type = osu::HitType::Spinner;
                object.EndTimeMs = object.TimeMs + 100;
            }

            if(i % 11 == 5)
            {
                object.X = map.HitObjects.back().X;
                object.Y = map.HitObjects.back().Y;
            }

            map.HitObjects.push_back(std::move(object));
        }

        return map;
    }

    bool smallShift(const osu::HitObject& before, const osu::HitObject& after)
    {
        const int dx = after.X - before.X;
        const int dy = after.Y - before.Y;

        if(dx * dx + dy * dy > 9 || before.TimeMs != after.TimeMs || before.ControlPoints.size() != after.ControlPoints.size()) return false;

        for(size_t i = 0; i < before.ControlPoints.size(); ++i)
        {
            if(after.ControlPoints[i].X - before.ControlPoints[i].X != dx || after.ControlPoints[i].Y - before.ControlPoints[i].Y != dy) return false;
        }

        return true;
    }
}

int main()
{
    tests::Checker checker;
    const osu::Beatmap original = sampleMap();
    osu::Beatmap marked = original;
    osu::EmbedFingerprint(marked, KEY, [](int) { return true; });

    bool invisible = true;

    for(size_t i = 0; i < original.HitObjects.size(); ++i) invisible = invisible && smallShift(original.HitObjects[i], marked.HitObjects[i]);

    checker.Expect(invisible, "marking only translates objects by at most 3 px");

    const osu::Beatmap parsed = osu::ParseBeatmap(osu::FormatBeatmap(marked, {}));
    const osu::FingerprintReport intact = osu::CheckFingerprint(parsed, KEY);
    checker.Expect(intact.Marked >= intact.Checked * 0.92 && intact.Score > 20.0, "fingerprint survives write then parse");
    checker.Expect(osu::CheckFingerprint(original, KEY).Score < 4.0, "unmarked map is not flagged");

    const std::array<std::byte, 4> audio = {std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    const std::array<std::byte, 4> otherAudio = {std::byte{1}, std::byte{2}, std::byte{3}, std::byte{5}};
    checker.Expect(osu::AudioKey(audio) != osu::AudioKey(otherAudio), "each song gets its own key");
    checker.Expect(osu::CheckFingerprint(parsed, osu::AudioKey(audio)).Score < 4.0, "wrong key finds nothing");

    osu::Beatmap edited = parsed;

    for(size_t i = 0; i < edited.HitObjects.size(); i += 2) edited.HitObjects[i].X += 5;

    const osu::FingerprintReport changed = osu::CheckFingerprint(edited, KEY);
    checker.Expect(changed.Marked < changed.Checked * 0.7 && changed.Score > 6.0, "half edited map is detected as modified");

    osu::Beatmap shifted = parsed;

    for(osu::HitObject& object : shifted.HitObjects)
    {
        object.TimeMs += 37;
        object.X = 512 - object.X;
        object.Y = 384 - object.Y;

        for(osu::ControlPoint& control : object.ControlPoints) control = {512.0 - control.X, 384.0 - control.Y};
    }

    checker.Expect(osu::CheckFingerprint(shifted, KEY).Marked == intact.Marked, "fingerprint survives offset change and flips");

    osu::Beatmap kept = original;
    osu::EmbedFingerprint(kept, KEY, [](int) { return false; });
    checker.Expect(osu::FormatBeatmap(kept, {}) == osu::FormatBeatmap(original, {}), "kept objects are left untouched");
    return checker.Finish("fingerprint");
}
