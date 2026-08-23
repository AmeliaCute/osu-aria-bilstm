#include <osu/BeatmapWriter.hpp>

#include <cmath>
#include <format>

namespace osubilstm::osu
{
    namespace
    {
        constexpr int TYPE_CIRCLE = 1;
        constexpr int TYPE_SLIDER = 2;
        constexpr int TYPE_NEW_COMBO = 4;
        constexpr int TYPE_SPINNER = 8;
        constexpr int COMBO_SKIP_SHIFT = 4;

        std::string number(double value)
        {
            if(std::abs(value - std::round(value)) < 1e-9) return std::format("{}", static_cast<long long>(std::llround(value)));

            return std::format("{:.12g}", value);
        }

        std::string general(const Beatmap& map, const BeatmapMetadata& metadata)
        {
            return std::format("[General]\nAudioFilename: {}\nAudioLeadIn: 0\nPreviewTime: {}\nCountdown: 0\nSampleSet: {}\nStackLeniency: 0.7\nMode: 0\nLetterboxInBreaks: 0\nWidescreenStoryboard: 1\n\n", map.AudioFilename, metadata.PreviewTimeMs, map.SampleSet);
        }

        std::string editorAndMetadata(const Beatmap& map, const BeatmapMetadata& metadata)
        {
            std::string text = "[Editor]\nDistanceSpacing: 1\nBeatDivisor: 4\nGridSize: 32\nTimelineZoom: 1\n\n";
            text += std::format("[Metadata]\nTitle:{}\nTitleUnicode:{}\nArtist:{}\nArtistUnicode:{}\nCreator:{}\nVersion:{}\nSource:{}\nTags:{}\nBeatmapID:0\nBeatmapSetID:-1\n\n", metadata.Title, metadata.Title, metadata.Artist, metadata.Artist, map.Creator, map.Version, metadata.Source, metadata.Tags);
            return text;
        }

        std::string difficulty(const Beatmap& map)
        {
            return std::format("[Difficulty]\nHPDrainRate:{}\nCircleSize:{}\nOverallDifficulty:{}\nApproachRate:{}\nSliderMultiplier:{}\nSliderTickRate:{}\n\n", number(map.HpDrainRate), number(map.CircleSize), number(map.OverallDifficulty), number(map.ApproachRate), number(map.SliderMultiplier), number(map.SliderTickRate));
        }

        std::string timingPoints(const Beatmap& map)
        {
            std::string text = "[TimingPoints]\n";

            for(const TimingPoint& point : map.TimingPoints) text += std::format("{},{},{},{},{},{},{},{}\n", number(point.OffsetMs), number(point.BeatLength), point.Meter, point.SampleSet, point.SampleIndex, point.Volume, point.Uninherited ? 1 : 0, point.Effects);

            return text + "\n";
        }

        int typeBits(const HitObject& object)
        {
            const int kind = object.Type == HitType::Slider ? TYPE_SLIDER : (object.Type == HitType::Spinner ? TYPE_SPINNER : TYPE_CIRCLE);
            return kind | (object.NewCombo ? TYPE_NEW_COMBO : 0) | ((object.ComboSkip & 7) << COMBO_SKIP_SHIFT);
        }

        std::string sliderFields(const HitObject& object)
        {
            std::string text(1, object.Curve);

            for(const ControlPoint& point : object.ControlPoints) text += std::format("|{}:{}", static_cast<int>(std::lround(point.X)), static_cast<int>(std::lround(point.Y)));

            text += std::format(",{},{}", object.Slides, number(object.Length));

            if(object.EdgeSounds.empty()) return text;

            std::string sounds;
            std::string sets;

            for(size_t edge = 0; edge < object.EdgeSounds.size(); ++edge)
            {
                sounds += std::format("{}{}", edge == 0 ? "" : "|", object.EdgeSounds[edge]);
                sets += std::format("{}{}", edge == 0 ? "" : "|", edge < object.EdgeSets.size() ? object.EdgeSets[edge] : "0:0");
            }

            return text + "," + sounds + "," + sets;
        }

        std::string hitObject(const HitObject& object)
        {
            const std::string head = std::format("{},{},{},{},{}", object.X, object.Y, object.TimeMs, typeBits(object), object.HitSound);

            if(object.Type == HitType::Slider) return std::format("{},{},{}\n", head, sliderFields(object), object.HitSample);
            if(object.Type == HitType::Spinner) return std::format("{},{},{}\n", head, object.EndTimeMs, object.HitSample);

            return std::format("{},{}\n", head, object.HitSample);
        }
    }

    std::string FormatBeatmap(const Beatmap& map, const BeatmapMetadata& metadata)
    {
        std::string text = "osu file format v14\n\n" + general(map, metadata) + editorAndMetadata(map, metadata) + difficulty(map) + "[Events]\n0,0,\"\",0,0\n\n" + timingPoints(map) + "[HitObjects]\n";

        for(const HitObject& object : map.HitObjects) text += hitObject(object);

        return text;
    }

    std::string SafeFileName(std::string_view text)
    {
        std::string name;

        for(char c : text) name += (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') ? '_' : c;

        return name;
    }
}
