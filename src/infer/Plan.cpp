#include <pack/MapDescriptors.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <infer/Plan.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace osubilstm::infer
{
    namespace
    {
        struct NamedIntensity
        {
            std::string_view Name;
            double Value;
        };

        constexpr NamedIntensity INTENSITIES[] = {{"calm", 0.2}, {"calme", 0.2}, {"quiet", 0.2}, {"soft", 0.35}, {"doux", 0.35}, {"normal", 0.5}, {"medium", 0.5}, {"strong", 0.7}, {"fort", 0.7}, {"loud", 0.7}, {"intense", 0.85}, {"peak", 1.0}, {"climax", 1.0}};

        std::string_view trim(std::string_view text)
        {
            const size_t first = text.find_first_not_of(" \t\r\n");

            if(first == std::string_view::npos) return {};

            return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
        }

        std::string lower(std::string_view text)
        {
            std::string result(trim(text));

            for(char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

            return result;
        }

        std::vector<std::string_view> split(std::string_view text, char separator)
        {
            std::vector<std::string_view> parts;
            size_t start = 0;

            while(start <= text.size())
            {
                const size_t end = std::min(text.find(separator, start), text.size());
                const std::string_view part = trim(text.substr(start, end - start));

                if(!part.empty()) parts.push_back(part);

                start = end + 1;
            }

            return parts;
        }

        double parseNumber(std::string_view text)
        {
            std::string_view body = trim(text);
            const bool percent = !body.empty() && body.back() == '%';

            if(percent) body = trim(body.substr(0, body.size() - 1));

            double value = 0.0;
            const auto [end, error] = std::from_chars(body.data(), body.data() + body.size(), value);

            if(error != std::errc{} || end != body.data() + body.size() || !std::isfinite(value)) throw std::invalid_argument(std::format("'{}' is not a number", text));

            return percent ? value / 100.0 : value;
        }

        bool parseSwitch(std::string_view text)
        {
            const std::string value = lower(text);

            if(value == "on" || value == "true" || value == "yes" || value == "1") return true;
            if(value == "off" || value == "false" || value == "no" || value == "0") return false;

            throw std::invalid_argument(std::format("'{}' is not on/off", text));
        }

        template <typename NameOf>
        std::string knownNames(int count, NameOf nameOf)
        {
            std::string names;

            for(int k = 0; k < count; ++k) names += std::format("{}{}", k == 0 ? "" : ", ", nameOf(k));

            return names;
        }

        template <typename NameOf>
        void addWeight(WeightMap& weights, std::string_view rawName, double value, int count, NameOf nameOf, const char* kind)
        {
            const std::string name = lower(rawName);

            for(int k = 0; k < count; ++k)
            {
                if(name != nameOf(k)) continue;

                weights[name] = std::clamp(value, 0.0, 1.0);
                return;
            }

            throw std::invalid_argument(std::format("unknown {} '{}' (known: {})", kind, name, knownNames(count, nameOf)));
        }

        template <typename NameOf>
        WeightMap parseWeights(std::string_view text, int count, NameOf nameOf, const char* kind, double defaultValue)
        {
            WeightMap weights;

            for(std::string_view item : split(text, ','))
            {
                const size_t separator = item.find_last_of("=:");

                if(separator == std::string_view::npos) addWeight(weights, item, defaultValue, count, nameOf, kind);
                else addWeight(weights, item.substr(0, separator), parseNumber(item.substr(separator + 1)), count, nameOf, kind);
            }

            return weights;
        }

        void setSegmentField(Segment& segment, std::string_view key, std::string_view value)
        {
            const std::string name = lower(key);

            if(name == "intensity") segment.Intensity = ParseIntensity(value);
            else if(name == "kiai") segment.Kiai = parseSwitch(value);
            else if(name == "density") segment.Density = std::max(0.05, parseNumber(value));
            else if(name == "stars") segment.Stars = std::max(0.1, parseNumber(value));
            else if(name == "creativity") segment.Creativity = std::clamp(parseNumber(value), 0.0, 1.0);
            else if(name == "tags") std::ranges::for_each(ParseTags(value), [&](const auto& tag) { segment.Tags[tag.first] = tag.second; });
            else if(name == "describe" || name == "descriptors") std::ranges::for_each(ParseDescriptors(value), [&](const auto& descriptor) { segment.Descriptors[descriptor.first] = descriptor.second; });
            else throw std::invalid_argument(std::format("unknown segment field '{}' (intensity, kiai, density, stars, creativity, tags, describe)", name));
        }

        double timeOf(const nlohmann::json& value)
        {
            return value.is_number() ? value.get<double>() : ParseTimecode(value.get<std::string>());
        }

        TimeRange rangeOf(const nlohmann::json& value)
        {
            if(value.is_string()) return ParseTimeRange(value.get<std::string>());

            const TimeRange range{timeOf(value.at("start")), timeOf(value.at("end"))};

            if(range.EndMs <= range.StartMs) throw std::invalid_argument(std::format("range {} ends before it starts", value.dump()));

            return range;
        }

        template <typename Parse>
        void readWeights(const nlohmann::json& value, WeightMap& weights, Parse parse)
        {
            if(value.is_string())
            {
                std::ranges::for_each(parse(value.get<std::string>()), [&](const auto& item) { weights[item.first] = item.second; });
                return;
            }

            for(const auto& [name, weight] : value.items()) std::ranges::for_each(parse(weight.is_number() ? std::format("{}={}", name, weight.get<double>()) : std::format("{}={}", name, weight.get<std::string>())), [&](const auto& item) { weights[item.first] = item.second; });
        }

        std::string scalarText(const nlohmann::json& value)
        {
            if(value.is_string()) return value.get<std::string>();
            if(value.is_boolean()) return value.get<bool>() ? "on" : "off";

            return std::format("{}", value.get<double>());
        }

        Segment segmentOf(const nlohmann::json& value)
        {
            if(value.is_string()) return ParseSegment(value.get<std::string>());

            Segment segment;
            segment.Range = rangeOf(value.contains("range") ? value.at("range") : value);

            for(const auto& [key, field] : value.items())
            {
                if(key == "range" || key == "start" || key == "end") continue;
                if(key == "tags") readWeights(field, segment.Tags, ParseTags);
                else if(key == "describe" || key == "descriptors") readWeights(field, segment.Descriptors, ParseDescriptors);
                else setSegmentField(segment, key, scalarText(field));
            }

            return segment;
        }
    }

    double ParseTimecode(std::string_view text)
    {
        const std::string value = lower(text);
        double timeMs = 0.0;

        if(value.ends_with("ms")) timeMs = parseNumber(std::string_view(value).substr(0, value.size() - 2));
        else if(value.ends_with('s')) timeMs = 1000.0 * parseNumber(std::string_view(value).substr(0, value.size() - 1));
        else
        {
            const std::vector<std::string_view> parts = split(value, ':');

            if(parts.empty() || parts.size() > 3) throw std::invalid_argument(std::format("'{}' is not a time (ms, 12.5s, m:ss.fff or mm:ss:mmm)", text));
            if(parts.size() == 1) timeMs = parseNumber(parts[0]);
            else if(parts.size() == 2) timeMs = 60000.0 * parseNumber(parts[0]) + 1000.0 * parseNumber(parts[1]);
            else timeMs = 60000.0 * parseNumber(parts[0]) + 1000.0 * parseNumber(parts[1]) + parseNumber(parts[2]);
        }

        if(timeMs < 0.0) throw std::invalid_argument(std::format("'{}' is a negative time", text));

        return timeMs;
    }

    TimeRange ParseTimeRange(std::string_view text)
    {
        const size_t dash = text.find('-', 1);

        if(dash == std::string_view::npos) throw std::invalid_argument(std::format("'{}' is not a range (start-end)", text));

        const TimeRange range{ParseTimecode(text.substr(0, dash)), ParseTimecode(text.substr(dash + 1))};

        if(range.EndMs <= range.StartMs) throw std::invalid_argument(std::format("range '{}' ends before it starts", text));

        return range;
    }

    std::vector<TimeRange> ParseTimeRanges(std::string_view text)
    {
        std::vector<TimeRange> ranges;

        for(std::string_view part : split(text, ',')) ranges.push_back(ParseTimeRange(part));

        return ranges;
    }

    double ParseIntensity(std::string_view text)
    {
        const std::string value = lower(text);

        for(const NamedIntensity& named : INTENSITIES)
        {
            if(named.Name == value) return named.Value;
        }

        return std::clamp(parseNumber(value), 0.0, 1.0);
    }

    WeightMap ParseTags(std::string_view text)
    {
        return parseWeights(text, config::N_TAGS, pack::TagName, "tag", 1.0);
    }

    WeightMap ParseDescriptors(std::string_view text)
    {
        WeightMap descriptors;

        for(std::string_view item : split(text, ','))
        {
            const size_t separator = item.find_last_of("=:");

            if(separator == std::string_view::npos) throw std::invalid_argument(std::format("descriptor '{}' needs a value (name=0..1)", item));

            addWeight(descriptors, item.substr(0, separator), parseNumber(item.substr(separator + 1)), config::N_DESCRIPTORS, pack::DescriptorName, "descriptor");
        }

        return descriptors;
    }

    Segment ParseSegment(std::string_view text)
    {
        const std::vector<std::string_view> fields = split(text, ';');

        if(fields.empty()) throw std::invalid_argument("empty segment");

        const std::string_view head = fields.front();
        const size_t dash = head.find('-', 1);

        if(dash == std::string_view::npos) throw std::invalid_argument(std::format("segment '{}' must start with a range (start-end)", text));

        const std::string_view tail = trim(head.substr(dash + 1));
        const size_t space = std::min(tail.find_first_of(" \t"), tail.size());
        Segment segment;
        segment.Range = ParseTimeRange(std::format("{}-{}", head.substr(0, dash), tail.substr(0, space)));

        if(!trim(tail.substr(space)).empty()) segment.Intensity = ParseIntensity(tail.substr(space));

        for(size_t f = 1; f < fields.size(); ++f)
        {
            const size_t equals = fields[f].find('=');

            if(equals == std::string_view::npos) segment.Intensity = ParseIntensity(fields[f]);
            else setSegmentField(segment, fields[f].substr(0, equals), fields[f].substr(equals + 1));
        }

        return segment;
    }

    Plan LoadPlan(const std::filesystem::path& path)
    {
        std::ifstream file(path);

        if(!file) throw std::runtime_error(std::format("cannot open plan {}", path.string()));

        const nlohmann::json root = nlohmann::json::parse(file);
        Plan plan;

        if(root.contains("tags")) readWeights(root.at("tags"), plan.Tags, ParseTags);
        if(root.contains("describe")) readWeights(root.at("describe"), plan.Descriptors, ParseDescriptors);

        for(const nlohmann::json& segment : root.value("segments", nlohmann::json::array())) plan.Segments.push_back(segmentOf(segment));
        for(const nlohmann::json& range : root.value("regenerate", nlohmann::json::array())) plan.Regenerate.push_back(rangeOf(range));

        return plan;
    }

    std::string FormatTimecode(double timeMs)
    {
        const long total = std::lround(std::max(0.0, timeMs));
        return std::format("{}:{:02}.{:03}", total / 60000, total / 1000 % 60, total % 1000);
    }

    std::string DescribeSegment(const Segment& segment)
    {
        std::string text = std::format("{}-{}", FormatTimecode(segment.Range.StartMs), FormatTimecode(segment.Range.EndMs));

        if(segment.Intensity) text += std::format(", intensity {:.2f}", *segment.Intensity);
        if(segment.Kiai) text += *segment.Kiai ? ", kiai on" : ", kiai off";
        if(segment.Density) text += std::format(", density {:.2f}", *segment.Density);
        if(segment.Stars) text += std::format(", {:.2f} stars", *segment.Stars);
        if(segment.Creativity) text += std::format(", creativity {:.2f}", *segment.Creativity);

        for(const auto& [name, value] : segment.Tags) text += std::format(", tag {} {:.0f} %", name, 100.0 * value);
        for(const auto& [name, value] : segment.Descriptors) text += std::format(", {} {:.2f}", name, value);

        return text;
    }
}
