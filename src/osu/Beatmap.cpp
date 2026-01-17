#include <osu/Beatmap.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>

namespace osubilstm::osu
{
    namespace
    {
        enum class Section
        {
            None,
            General,
            Metadata,
            Difficulty,
            TimingPoints,
            HitObjects
        };

        std::string_view trim(std::string_view text)
        {
            while(!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
            while(!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);

            return text;
        }

        std::vector<std::string_view> splitTrimmed(std::string_view text, char delimiter)
        {
            std::vector<std::string_view> tokens;
            size_t start = 0;

            while(start < text.size())
            {
                const size_t end = text.find(delimiter, start);
                const size_t stop = end == std::string_view::npos ? text.size() : end;
                tokens.push_back(trim(text.substr(start, stop - start)));
                start = stop + 1;
            }

            return tokens;
        }

        double parseDouble(std::string_view text)
        {
            text = trim(text);

            if(!text.empty() && text.front() == '+') text.remove_prefix(1);

            double value = 0.0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            return error == std::errc() ? value : 0.0;
        }

        int parseInt(std::string_view text)
        {
            text = trim(text);

            if(!text.empty() && text.front() == '+') text.remove_prefix(1);

            int value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            return error == std::errc() ? value : 0;
        }

        Section sectionFromHeader(std::string_view header)
        {
            if(header == "[General]") return Section::General;
            if(header == "[Metadata]") return Section::Metadata;
            if(header == "[Difficulty]") return Section::Difficulty;
            if(header == "[TimingPoints]") return Section::TimingPoints;
            if(header == "[HitObjects]") return Section::HitObjects;

            return Section::None;
        }

        bool splitKeyValue(std::string_view line, std::string_view& key, std::string_view& value)
        {
            const size_t colon = line.find(':');

            if(colon == std::string_view::npos) return false;

            key = trim(line.substr(0, colon));
            value = line.substr(colon + 1);
            return true;
        }

        void parseGeneral(std::string_view line, Beatmap& map)
        {
            std::string_view key;
            std::string_view value;

            if(line.starts_with("//") || !splitKeyValue(line, key, value)) return;

            value = trim(value);

            if(key == "AudioFilename") map.AudioFilename = value;
            else if(key == "SampleSet") map.SampleSet = value;
            else if(key == "Mode") map.Mode = parseInt(value);
        }

        void parseMetadata(std::string_view line, Beatmap& map)
        {
            std::string_view key;
            std::string_view value;

            if(!splitKeyValue(line, key, value)) return;

            value = trim(value);

            if(key == "Creator") map.Creator = value;
            else if(key == "Version") map.Version = value;
            else if(key == "BeatmapID") map.BeatmapId = parseInt(value);
            else if(key == "BeatmapSetID") map.BeatmapSetId = parseInt(value);
        }

        void parseDifficulty(std::string_view line, Beatmap& map)
        {
            std::string_view key;
            std::string_view value;

            if(!splitKeyValue(line, key, value)) return;

            if(key == "HPDrainRate") map.HpDrainRate = parseDouble(value);
            else if(key == "CircleSize") map.CircleSize = parseDouble(value);
            else if(key == "OverallDifficulty") map.OverallDifficulty = parseDouble(value);
            else if(key == "ApproachRate") map.ApproachRate = parseDouble(value);
            else if(key == "SliderMultiplier") map.SliderMultiplier = parseDouble(value);
            else if(key == "SliderTickRate") map.SliderTickRate = parseDouble(value);
        }

        void parseTimingPoint(std::string_view line, Beatmap& map)
        {
            if(line.starts_with("//")) return;

            const std::vector<std::string_view> fields = splitTrimmed(line, ',');

            if(fields.size() < 2) return;

            TimingPoint point;
            point.OffsetMs = parseDouble(fields[0]);
            point.BeatLength = parseDouble(fields[1]);

            if(fields.size() >= 3) point.Meter = parseInt(fields[2]);
            if(fields.size() >= 4) point.SampleSet = parseInt(fields[3]);
            if(fields.size() >= 5) point.SampleIndex = parseInt(fields[4]);
            if(fields.size() >= 6) point.Volume = parseInt(fields[5]);

            point.Uninherited = fields.size() >= 7 ? parseInt(fields[6]) == 1 : point.BeatLength > 0.0;

            if(fields.size() >= 8) point.Effects = parseInt(fields[7]);

            map.TimingPoints.push_back(point);
        }

        void parseCurve(std::string_view curve, HitObject& object)
        {
            const size_t pipe = curve.find('|');

            if(pipe == std::string_view::npos) return;

            const char kind = curve.front();
            object.Curve = (kind == 'C' || kind == 'L' || kind == 'P') ? kind : 'B';

            for(std::string_view point : splitTrimmed(curve.substr(pipe + 1), '|'))
            {
                const size_t colon = point.find(':');

                if(colon == std::string_view::npos) continue;

                object.ControlPoints.push_back({parseDouble(point.substr(0, colon)), parseDouble(point.substr(colon + 1))});
            }
        }

        void parseSliderParameters(const std::vector<std::string_view>& fields, HitObject& object)
        {
            parseCurve(fields[5], object);
            object.Slides = parseInt(fields[6]);
            object.Length = parseDouble(fields[7]);
            size_t index = 8;

            if(index < fields.size() && !fields[index].empty() && fields[index].find(':') == std::string_view::npos)
            {
                for(std::string_view sound : splitTrimmed(fields[index], '|')) object.EdgeSounds.push_back(parseInt(sound));

                ++index;
            }

            if(index < fields.size() && fields[index].find(':') != std::string_view::npos && fields[index].find('|') != std::string_view::npos)
            {
                for(std::string_view set : splitTrimmed(fields[index], '|')) object.EdgeSets.emplace_back(set);

                ++index;
            }

            if(index >= fields.size()) return;

            object.HitSample = fields[index];

            for(size_t rest = index + 1; rest < fields.size(); ++rest) object.HitSample.append(",").append(fields[rest]);
        }

        void parseHitObject(std::string_view line, Beatmap& map)
        {
            if(line.starts_with("//")) return;

            const std::vector<std::string_view> fields = splitTrimmed(line, ',');

            if(fields.size() < 5) return;

            HitObject object;
            object.X = parseInt(fields[0]);
            object.Y = parseInt(fields[1]);
            object.TimeMs = parseInt(fields[2]);
            const int typeBits = parseInt(fields[3]);
            object.HitSound = parseInt(fields[4]);
            object.Type = (typeBits & 1) ? HitType::Circle : (typeBits & 2) ? HitType::Slider
                                                         : (typeBits & 8)   ? HitType::Spinner
                                                                            : HitType::Circle;
            object.NewCombo = (typeBits & 4) != 0;
            object.ComboSkip = (typeBits & 0x70) >> 4;

            if(object.Type == HitType::Circle && fields.size() >= 6) object.HitSample = fields[5];
            else if(object.Type == HitType::Slider && fields.size() >= 8) parseSliderParameters(fields, object);
            else if(object.Type == HitType::Spinner && fields.size() >= 6) object.EndTimeMs = parseInt(fields[5]);

            if(object.Type == HitType::Spinner && fields.size() >= 7) object.HitSample = fields[6];

            map.HitObjects.push_back(std::move(object));
        }

        void parseLine(Section section, std::string_view line, Beatmap& map)
        {
            switch(section)
            {
                case Section::General: parseGeneral(line, map); break;
                case Section::Metadata: parseMetadata(line, map); break;
                case Section::Difficulty: parseDifficulty(line, map); break;
                case Section::TimingPoints: parseTimingPoint(line, map); break;
                case Section::HitObjects: parseHitObject(line, map); break;
                case Section::None: break;
            }
        }
    }

    double Beatmap::SliderVelocityAt(double timeMs) const
    {
        double velocity = 1.0;

        for(const TimingPoint& point : TimingPoints)
        {
            if(point.OffsetMs > timeMs) break;

            velocity = point.Uninherited ? 1.0 : std::clamp(point.VelocityMultiplier(), 0.1, 10.0);
        }

        return velocity;
    }

    Beatmap ParseBeatmap(std::string_view content)
    {
        Beatmap map;
        Section section = Section::None;
        size_t start = 0;

        while(start < content.size())
        {
            const size_t end = content.find('\n', start);
            const size_t stop = end == std::string_view::npos ? content.size() : end;
            const std::string_view raw = content.substr(start, stop - start);
            start = stop + 1;

            if(raw.starts_with('['))
            {
                section = sectionFromHeader(trim(raw));
                continue;
            }

            const std::string_view line = trim(raw);

            if(line.empty()) continue;

            parseLine(section, line, map);
        }

        std::ranges::stable_sort(map.TimingPoints, {}, &TimingPoint::OffsetMs);
        std::ranges::stable_sort(map.HitObjects, {}, &HitObject::TimeMs);
        return map;
    }
}
