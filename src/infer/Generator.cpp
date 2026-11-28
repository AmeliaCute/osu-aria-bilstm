#include <kernels/HostMath.hpp>
#include <osu/BeatmapWriter.hpp>
#include <osu/Fingerprint.hpp>
#include <osu/OszWriter.hpp>
#include <osu/SliderPath.hpp>
#include <pack/MapDescriptors.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/PackReader.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <infer/Generator.hpp>
#include <infer/Placement.hpp>
#include <infer/Predictor.hpp>
#include <infer/Priors.hpp>
#include <infer/Rhythm.hpp>
#include <infer/Song.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace osubilstm::infer
{
    namespace
    {
        constexpr double MINIMUM_GAIN = 0.05;
        constexpr double WEAK_SEGMENT_FRACTION = 0.25;
        constexpr double PATTERN_CONFIDENCE = 0.65;
        constexpr double PATTERN_TOLERANCE = 0.3;
        constexpr int PATTERN_TRANSFORMS = 4;
        constexpr double RHYTHM_REPEAT_RATIO = 0.85;
        constexpr double RHYTHM_COUNT_RATIO = 1.2;
        constexpr double KNOB_QUANTILE_SPREAD = 0.4;
        constexpr double SPAN_LIMIT_MS = 9000.0;
        constexpr int MAX_SPAN_BARS = 4;
        constexpr double SPEED_PERCENTILE = 0.95;
        constexpr double SPEED_MARGIN = 1.25;
        constexpr double ENERGY_TEMPERATURE = 0.15;
        constexpr double TIMING_VOLUME = 70;
        constexpr double PREVIEW_FRACTION = 0.4;
        constexpr double NEUTRAL_INTENSITY = 0.5;
        constexpr double INTENSITY_OCTAVES = 1.6;
        constexpr double INTENSITY_ENERGY_Z = 3.0;
        constexpr double KIAI_ON_INTENSITY = 0.85;
        constexpr double KIAI_OFF_INTENSITY = 0.2;
        constexpr double BASE_TEMPERATURE = 0.6;
        constexpr double CREATIVITY_TEMPERATURE = 0.8;
        constexpr double EDIT_RHYTHM_NOISE = 0.6;
        constexpr int EDIT_RHYTHM_ATTEMPTS = 6;
        constexpr double EDIT_MAX_SHARED_TIMES = 0.6;
        constexpr double EDIT_MIN_CREATIVITY = 0.5;
        constexpr double EDIT_MIN_MOVE_PX = 40.0;
        constexpr double EDIT_NEW_NOTE_PX = 2.0 * EDIT_MIN_MOVE_PX;
        constexpr const char* DEFAULT_ARTIST = "Unknown";
        constexpr const char* DEFAULT_CREATOR = "osu-bilstm";

        enum class Content
        {
            Empty,
            Timing,
            Placeholders,
            Placed
        };

        struct Span
        {
            size_t First;
            size_t Last;
            WindowRequest Request;
        };

        struct Variant
        {
            pack::DiffInfo Info{};
            double Density = 1.6;
            std::array<float, config::N_STYLE> Style{};
            double Stars = 5.0;
            double Creativity = 0.5;
        };

        struct VariantRun
        {
            size_t VariantIndex;
            int FirstFrame;
            int EndFrame;
        };

        int descriptorIndex(const std::string& name)
        {
            for(int k = 0; k < config::N_DESCRIPTORS; ++k)
            {
                if(name == pack::DescriptorName(k)) return k;
            }

            return -1;
        }

        double intensityFactor(double intensity)
        {
            return std::exp2((intensity - NEUTRAL_INTENSITY) * INTENSITY_OCTAVES);
        }

        double temperatureFor(double creativity)
        {
            return BASE_TEMPERATURE + CREATIVITY_TEMPERATURE * creativity;
        }

        Song withIntensity(Song song, const std::vector<Segment>& segments)
        {
            for(const Segment& segment : segments)
            {
                if(!segment.Intensity || song.Music.empty()) continue;

                const int shift = static_cast<int>(std::lround((*segment.Intensity - NEUTRAL_INTENSITY) * INTENSITY_ENERGY_Z * pack::RELATIVE_ENERGY_SCALE));
                const int first = std::clamp(pack::MsToFrame(segment.Range.StartMs), 0, song.Frames);
                const int end = std::clamp(pack::MsToFrame(segment.Range.EndMs), first, song.Frames);

                for(int t = first; t < end; ++t) song.Music[t].RelativeEnergy = static_cast<int8_t>(std::clamp(song.Music[t].RelativeEnergy + shift, -127, 127));
            }

            return song;
        }

        std::string readText(const std::filesystem::path& path)
        {
            std::ifstream file(path, std::ios::binary);

            if(!file) throw std::runtime_error(std::format("cannot open {}", path.string()));

            std::ostringstream text;
            text << file.rdbuf();
            return text.str();
        }

        std::string metadataValue(std::string_view text, std::string_view key)
        {
            size_t start = 0;

            while(start < text.size())
            {
                const size_t end = std::min(text.find('\n', start), text.size());
                std::string_view line = text.substr(start, end - start);
                start = end + 1;

                if(!line.starts_with(key) || line.size() <= key.size() || line[key.size()] != ':') continue;

                line.remove_prefix(key.size() + 1);

                while(!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
                while(!line.empty() && line.front() == ' ') line.remove_prefix(1);

                return std::string(line);
            }

            return {};
        }

        std::vector<KiaiRange> withKiai(const std::vector<KiaiRange>& ranges, const TimeRange& range, bool enabled)
        {
            std::vector<KiaiRange> result;

            for(const KiaiRange& kiai : ranges)
            {
                if(kiai.EndMs <= range.StartMs || kiai.StartMs >= range.EndMs)
                {
                    result.push_back(kiai);
                    continue;
                }

                if(kiai.StartMs < range.StartMs) result.push_back({kiai.StartMs, range.StartMs});
                if(kiai.EndMs > range.EndMs) result.push_back({range.EndMs, kiai.EndMs});
            }

            if(enabled) result.push_back({range.StartMs, range.EndMs});

            std::ranges::sort(result, {}, &KiaiRange::StartMs);
            std::vector<KiaiRange> merged;

            for(const KiaiRange& kiai : result)
            {
                if(!merged.empty() && kiai.StartMs <= merged.back().EndMs) merged.back().EndMs = std::max(merged.back().EndMs, kiai.EndMs);
                else merged.push_back(kiai);
            }

            return merged;
        }

        std::vector<TimeRange> mergedRanges(std::vector<TimeRange> ranges)
        {
            std::ranges::sort(ranges, {}, &TimeRange::StartMs);
            std::vector<TimeRange> merged;

            for(const TimeRange& range : ranges)
            {
                if(!merged.empty() && range.StartMs <= merged.back().EndMs) merged.back().EndMs = std::max(merged.back().EndMs, range.EndMs);
                else merged.push_back(range);
            }

            return merged;
        }

        class Session
        {
            public:
            Session(const GenerateOptions& generateOptions, const ProgressLog& progress)
                : options(generateOptions), log(progress), pack(generateOptions.PackDirectory), prior(PriorForStars(pack, generateOptions.Stars)), song(withIntensity(LoadSong(generateOptions.AudioPath, pack.Statistics()), generateOptions.Segments)), predictor(generateOptions.CheckpointPath, song, generateOptions.Batch), random(generateOptions.Seed)
            {
                if(predictor.PredictsDescriptors() && pack.Header().Version < pack::FORMAT_VERSION) throw std::runtime_error(std::format("{} is pack format v{} without slider path prototypes; this checkpoint needs a v{} pack (--pack)", options.PackDirectory.string(), pack.Header().Version, pack::FORMAT_VERSION));

                log(std::format("[song] {} : {:.1f} s, {} frames; prior from {} difficulties near {:.2f} stars", song.AudioPath.filename().string(), song.DurationMs() / 1000.0, song.Frames, prior.Samples, options.Stars));
                variants.push_back(initialVariant());

                if(options.EditPath) loadEdit();

                initialiseInfo(variants.front());
                logStyle(variants.front(), options.EditPath ? "edited map" : "star prior");
                buildRuns();
            }

            GenerateReport Run()
            {
                const bool timingFromMap = editMap && std::ranges::any_of(editMap->TimingPoints, [](const osu::TimingPoint& point) { return point.Uninherited && point.BeatLength > 0.0; });
                std::optional<FrameOutputs> timing;

                if(timingFromMap) loadEditTiming();
                else timing = detectTiming();

                if(timing && !editMap) predictStyle(*timing);

                buildSegments(timing && !editMap ? &*timing : nullptr);
                timing.reset();
                applySegmentKiai();

                if(editMap) regenerateEdits();
                else
                {
                    pickRhythm();
                    placeAll();
                }

                for(int round = 0; round < options.ReviewRounds; ++round) review(round);

                write();
                return report;
            }

            private:
            const GenerateOptions& options;
            const ProgressLog& log;
            pack::PackReader pack;
            DifficultyPrior prior;
            Song song;
            Predictor predictor;
            std::mt19937 random;
            std::vector<Variant> variants;
            std::vector<uint32_t> frameVariant;
            std::vector<VariantRun> runs;
            std::optional<osu::Beatmap> editMap;
            std::string editTitle;
            std::string editArtist;
            std::string editVersion;
            std::vector<TimeRange> editRanges;
            std::vector<PlacedNote> editOriginal;
            double editMovedPx = 0.0;
            int editPlaced = 0;
            std::vector<TempoSection> sections;
            std::vector<KiaiRange> kiai;
            std::vector<double> times;
            std::vector<PlacedNote> notes;
            GenerateReport report;

            Variant initialVariant() const
            {
                Variant variant;
                variant.Density = options.Density.value_or(prior.Density);
                variant.Style = prior.Style;
                variant.Style[config::STYLE_SLIDERS] = static_cast<float>(options.SliderShare.value_or(prior.Style[config::STYLE_SLIDERS]));
                variant.Style[config::STYLE_TRIPLETS] = static_cast<float>(options.TripletShare.value_or(prior.Style[config::STYLE_TRIPLETS]));
                variant.Style[config::STYLE_STREAMS] = static_cast<float>(options.StreamShare.value_or(prior.Style[config::STYLE_STREAMS]));
                variant.Style[config::STYLE_SPACING] = static_cast<float>(options.SpacingPx ? *options.SpacingPx / config::STYLE_SPACING_PX : prior.Style[config::STYLE_SPACING]);
                variant.Stars = options.Stars;
                variant.Creativity = options.Creativity;
                return variant;
            }

            void logStyle(const Variant& variant, const std::string& source) const
            {
                log(std::format("[style] {}: density {:.2f} notes/beat, sliders {:.0f} %, triplets {:.0f} %, streams {:.0f} %, spacing {:.0f} px", source, variant.Density, 100.0 * variant.Style[config::STYLE_SLIDERS], 100.0 * variant.Style[config::STYLE_TRIPLETS], 100.0 * variant.Style[config::STYLE_STREAMS], variant.Style[config::STYLE_SPACING] * config::STYLE_SPACING_PX));

                if(!predictor.PredictsDescriptors()) return;

                std::string line;

                for(int k = config::N_LEGACY_KNOBS; k < config::N_DESCRIPTORS; ++k) line += std::format("{}{} {:.2f}", line.empty() ? "" : ", ", pack::DescriptorName(k), variant.Info.Descriptors[k] / 255.0);
                for(int t = 0; t < config::N_TAGS && variant.Info.TagsKnown; ++t) line += variant.Info.Tags[t] ? std::format(", tag {} {:.0f} %", pack::TagName(t), variant.Info.Tags[t] / 2.55) : "";

                log("[style] " + line);
            }

            int knobRow(int knob) const
            {
                return knob < config::N_KNOBS ? config::OUT_KNOBS + knob * config::N_KNOB_BINS : config::OUT_DESCRIPTORS + (knob - config::N_KNOBS) * config::N_KNOB_BINS;
            }

            double chooseKnob(const FrameOutputs& outputs, int knob, int firstFrame, int endFrame)
            {
                std::array<double, config::N_KNOB_BINS> distribution{};

                for(int t = firstFrame; t < endFrame; ++t)
                {
                    const float* logits = outputs.Row(t) + knobRow(knob);
                    const float largest = *std::max_element(logits, logits + config::N_KNOB_BINS);
                    double sum = 0.0;

                    for(int k = 0; k < config::N_KNOB_BINS; ++k) sum += std::exp(logits[k] - largest);
                    for(int k = 0; k < config::N_KNOB_BINS; ++k) distribution[k] += std::exp(logits[k] - largest) / sum;
                }

                const double spread = KNOB_QUANTILE_SPREAD * options.Creativity;
                const double quantile = std::uniform_real_distribution<double>(0.5 - spread, 0.5 + spread)(random);
                const double width = 1.0 / (config::N_KNOB_BINS - 1);
                const double frames = std::max(1, endFrame - firstFrame);
                double below = 0.0;

                for(int k = 0; k < config::N_KNOB_BINS; ++k)
                {
                    const double mass = distribution[k] / frames;

                    if(below + mass < quantile || mass <= 0.0)
                    {
                        below += mass;
                        continue;
                    }

                    return std::clamp((k - 0.5 + (quantile - below) / mass) * width, 0.0, 1.0);
                }

                return 1.0;
            }

            bool userDescriptor(int knob) const
            {
                const std::optional<double> legacy[config::N_LEGACY_KNOBS] = {options.Density, options.SliderShare, options.TripletShare, options.StreamShare, options.SpacingPx};
                return (knob < config::N_LEGACY_KNOBS && legacy[knob]) || options.Descriptors.contains(pack::DescriptorName(knob));
            }

            uint32_t hiddenDescriptors() const
            {
                uint32_t mask = 0u;

                for(int k = 0; k < config::N_DESCRIPTORS; ++k) mask |= userDescriptor(k) ? 0u : 1u << k;

                return mask;
            }

            static void setDescriptor(Variant& variant, int knob, double value)
            {
                variant.Info.Descriptors[knob] = static_cast<uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));

                if(knob == 0) variant.Density = std::clamp(value, 0.0, 1.0) * config::DENSITY_MAX;
                if(knob > 0 && knob < config::N_LEGACY_KNOBS) variant.Style[knob - 1] = static_cast<float>(std::clamp(value, 0.0, 1.0));
            }

            static void applyTags(Variant& variant, const WeightMap& tags)
            {
                for(const auto& [name, value] : tags)
                {
                    for(int t = 0; t < config::N_TAGS; ++t)
                    {
                        if(name == pack::TagName(t)) variant.Info.Tags[t] = static_cast<uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));
                    }
                }

                variant.Info.TagsKnown = std::ranges::any_of(variant.Info.Tags, [](uint8_t tag) { return tag > 0; }) ? 1 : 0;
            }

            void initialiseInfo(Variant& variant) const
            {
                setDescriptor(variant, 0, variant.Density / config::DENSITY_MAX);

                for(int k = 0; k < config::N_STYLE; ++k) setDescriptor(variant, 1 + k, variant.Style[k]);
                for(const auto& [name, value] : options.Descriptors) setDescriptor(variant, descriptorIndex(name), value);

                applyTags(variant, options.Tags);
            }

            void predictStyle(const FrameOutputs& outputs)
            {
                if(!predictor.PredictsKnobs()) return;

                const int count = predictor.PredictsDescriptors() ? config::N_DESCRIPTORS : config::N_KNOBS;

                for(int k = 0; k < count; ++k)
                {
                    if(!userDescriptor(k)) setDescriptor(variants.front(), k, chooseKnob(outputs, k, 0, outputs.Frames()));
                }

                report.StyleFromMusic = true;
                logStyle(variants.front(), "read from the music");
            }

            int frameOf(double timeMs) const
            {
                return std::clamp(pack::MsToFrame(timeMs), 0, song.Frames - 1);
            }

            int frameEnd(double timeMs) const
            {
                return std::clamp(pack::MsToFrame(timeMs), 0, song.Frames);
            }

            void buildRuns()
            {
                frameVariant.assign(static_cast<size_t>(song.Frames), 0u);

                for(size_t s = 0; s < options.Segments.size(); ++s)
                {
                    const TimeRange& range = options.Segments[s].Range;
                    std::fill(frameVariant.begin() + frameEnd(range.StartMs), frameVariant.begin() + std::max(frameEnd(range.StartMs), frameEnd(range.EndMs)), static_cast<uint32_t>(s + 1));
                }

                for(int t = 0; t < song.Frames;)
                {
                    int end = t;

                    while(end < song.Frames && frameVariant[end] == frameVariant[t]) ++end;

                    if(frameVariant[t] != 0u) runs.push_back({frameVariant[t], t, end});

                    t = end;
                }
            }

            size_t variantAt(double timeMs) const
            {
                return frameVariant.empty() ? 0 : frameVariant[frameOf(timeMs)];
            }

            void buildSegments(const FrameOutputs* outputs)
            {
                const int count = !outputs || !predictor.PredictsKnobs() ? 0 : (predictor.PredictsDescriptors() ? config::N_DESCRIPTORS : config::N_KNOBS);

                for(const Segment& segment : options.Segments)
                {
                    Variant variant = variants.front();
                    variant.Stars = segment.Stars.value_or(variant.Stars);
                    variant.Creativity = segment.Creativity.value_or(variant.Creativity);
                    auto fixed = [&](int knob) {
                        return userDescriptor(knob) || segment.Descriptors.contains(pack::DescriptorName(knob)) || (knob == pack::DESC_DENSITY && segment.Density);
                    };

                    for(int k = 0; k < count; ++k)
                    {
                        if(!fixed(k)) setDescriptor(variant, k, chooseKnob(*outputs, k, frameOf(segment.Range.StartMs), std::max(frameOf(segment.Range.StartMs) + 1, frameEnd(segment.Range.EndMs))));
                    }

                    if(segment.Intensity) applyIntensity(variant, segment, *segment.Intensity);

                    for(const auto& [name, value] : segment.Descriptors) setDescriptor(variant, descriptorIndex(name), value);

                    if(segment.Density) setDescriptor(variant, pack::DESC_DENSITY, *segment.Density / config::DENSITY_MAX);

                    applyTags(variant, segment.Tags);
                    variants.push_back(variant);
                    log("[segment] " + DescribeSegment(segment));
                    logStyle(variant, std::format("segment {}", variants.size() - 1));
                }
            }

            static void applyIntensity(Variant& variant, const Segment& segment, double intensity)
            {
                const double factor = intensityFactor(intensity);
                const int scaled[] = {pack::DESC_DENSITY, pack::DESC_SPACING, pack::DESC_JUMPS};

                for(int knob : scaled)
                {
                    if(segment.Descriptors.contains(pack::DescriptorName(knob)) || (knob == pack::DESC_DENSITY && segment.Density)) continue;

                    setDescriptor(variant, knob, pack::DescriptorValue(variant.Info, knob) * factor);
                }
            }

            void applySegmentKiai()
            {
                for(const Segment& segment : options.Segments)
                {
                    std::optional<bool> enabled = segment.Kiai;

                    if(!enabled && segment.Intensity && *segment.Intensity >= KIAI_ON_INTENSITY) enabled = true;
                    if(!enabled && segment.Intensity && *segment.Intensity <= KIAI_OFF_INTENSITY) enabled = false;
                    if(!enabled) continue;

                    kiai = withKiai(kiai, segment.Range, *enabled);
                }

                report.KiaiRanges = static_cast<int>(kiai.size());
            }

            bool kiaiAt(double timeMs) const
            {
                return std::ranges::any_of(kiai, [timeMs](const KiaiRange& range) { return timeMs >= range.StartMs - 1.0 && timeMs < range.EndMs - 1.0; });
            }

            double velocityAt(double timeMs, bool placed) const
            {
                double velocity = 1.0;

                for(const PlacedNote& note : notes)
                {
                    if(!placed || note.Object.TimeMs > timeMs + 0.5) break;
                    if(note.Object.Type == osu::HitType::Slider) velocity = note.Velocity;
                }

                return velocity;
            }

            std::vector<osu::TimingPoint> timingPoints(bool placed) const
            {
                std::vector<osu::TimingPoint> points;
                const int volume = static_cast<int>(TIMING_VOLUME);
                auto green = [&](double timeMs, double velocity) {
                    return osu::TimingPoint{timeMs, -100.0 / velocity, SectionAt(sections, timeMs).Meter, 0, 0, volume, false, kiaiAt(timeMs) ? 1 : 0};
                };

                for(const TempoSection& section : sections)
                {
                    points.push_back({section.OffsetMs, section.BeatMs(), section.Meter, 0, 0, volume, true, kiaiAt(section.OffsetMs) ? 1 : 0});

                    if(placed && velocityAt(section.OffsetMs, placed) != 1.0) points.push_back(green(section.OffsetMs, velocityAt(section.OffsetMs, placed)));
                }

                for(const KiaiRange& range : kiai)
                {
                    points.push_back(green(range.StartMs, velocityAt(range.StartMs, placed)));
                    points.push_back(green(range.EndMs, velocityAt(range.EndMs, placed)));
                }

                double current = 1.0;

                for(const PlacedNote& note : notes)
                {
                    if(!placed || note.Object.Type != osu::HitType::Slider || note.Velocity == current) continue;

                    current = note.Velocity;
                    points.push_back(green(note.Object.TimeMs, current));
                }

                std::ranges::stable_sort(points, [](const osu::TimingPoint& a, const osu::TimingPoint& b) { return a.OffsetMs < b.OffsetMs || (a.OffsetMs == b.OffsetMs && a.Uninherited && !b.Uninherited); });
                return points;
            }

            std::string versionName() const
            {
                if(!options.Version.empty()) return options.Version;

                return editVersion.empty() ? std::format("AI {:.1f}★", options.Stars) : editVersion;
            }

            std::string creatorName() const
            {
                if(!options.Creator.empty()) return options.Creator;

                return editMap && !editMap->Creator.empty() ? editMap->Creator : DEFAULT_CREATOR;
            }

            osu::Beatmap beatmap(Content content) const
            {
                osu::Beatmap map;
                map.AudioFilename = song.AudioPath.filename().string();
                map.Creator = creatorName();
                map.Version = versionName();
                map.CircleSize = options.CircleSize.value_or(prior.CircleSize);
                map.ApproachRate = options.ApproachRate.value_or(prior.ApproachRate);
                map.OverallDifficulty = options.OverallDifficulty.value_or(prior.OverallDifficulty);
                map.HpDrainRate = options.HpDrainRate.value_or(prior.HpDrainRate);
                map.SliderMultiplier = options.SliderMultiplier.value_or(prior.SliderMultiplier);
                map.SliderTickRate = prior.SliderTickRate;

                if(content != Content::Empty) map.TimingPoints = timingPoints(content == Content::Placed);

                if(content == Content::Placeholders)
                {
                    for(double time : times)
                    {
                        osu::HitObject placeholder;
                        placeholder.TimeMs = static_cast<int>(std::lround(time));
                        map.HitObjects.push_back(placeholder);
                    }
                }

                if(content != Content::Placed) return map;

                for(size_t i = 0; i < notes.size(); ++i)
                {
                    osu::HitObject object = notes[i].Object;
                    object.NewCombo = object.NewCombo || i == 0 || notes[i - 1].Object.Type == osu::HitType::Spinner;
                    map.HitObjects.push_back(std::move(object));
                }

                return map;
            }

            pack::EncodedDiff encode(Content content, size_t variantIndex) const
            {
                const Variant& variant = variants[variantIndex];
                pack::EncodedDiff diff = pack::EncodeDiff(beatmap(content), song.Frames);
                diff.Record.Density = static_cast<float>(variant.Density);
                diff.Record.StarRating = static_cast<float>(variant.Stars);
                std::ranges::copy(variant.Style, diff.Record.Style);
                diff.Info = variant.Info;
                return diff;
            }

            FrameOutputs passOutputs(Content content, const PassMode& mode)
            {
                FrameOutputs outputs = predictor.RunSong(encode(content, 0), mode, 0.0f);

                for(const VariantRun& run : runs) predictor.RunRange(encode(content, run.VariantIndex), mode, 0.0f, run.FirstFrame, run.EndFrame, outputs);

                return outputs;
            }

            FrameOutputs detectTiming()
            {
                FrameOutputs outputs = predictor.RunSong(encode(Content::Empty, 0), {true, false, !predictor.PredictsDescriptors(), predictor.PredictsDescriptors() ? hiddenDescriptors() : 0u}, 0.0f);

                if(options.Bpm && options.OffsetMs) sections = {{0.0, *options.Bpm, *options.OffsetMs, 4}};
                else if(options.Bpm) sections = FitTempo(outputs, *options.Bpm);
                else sections = DetectTempo(outputs);

                kiai = DetectKiai(outputs, sections);
                report.Sections = sections;

                for(const TempoSection& section : sections) log(std::format("[timing] from {:.0f} ms: {:.2f} BPM, offset {:.0f} ms, {}/4 (tempo head {:.1f} BPM, beat fit {:.3f})", section.StartMs, section.Bpm, section.OffsetMs, section.Meter, section.HeadBpm, section.BeatScore));

                log(std::format("[timing] {} kiai section(s)", kiai.size()));
                return outputs;
            }

            RhythmSettings rhythmSettings() const
            {
                RhythmSettings settings;
                settings.Density = variants.front().Density;
                settings.MinimumGapBeats = options.Stars < 2.0 ? 0.5 : (options.Stars >= 5.5 ? 1.0 / 6.0 : 0.25);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
                return settings;
            }

            void pickRhythm()
            {
                const FrameOutputs outputs = passOutputs(Content::Timing, {false, false, false, 0u});
                RhythmSettings settings = rhythmSettings();

                for(const VariantRun& run : runs) settings.Regions.push_back({run.FirstFrame, run.EndFrame, variants[run.VariantIndex].Density, -1});

                const RhythmResult rhythm = PickNoteTimes(outputs, sections, settings);
                times = rhythm.TimesMs;
                repeatRhythm(outputs);
                report.Threshold = rhythm.Threshold;
                report.Density = rhythm.ActiveBeats > 0.0 ? times.size() / rhythm.ActiveBeats : 0.0;
                log(std::format("[rhythm] {} notes over {:.0f} active beats (threshold {:.3f})", times.size(), rhythm.ActiveBeats, rhythm.Threshold));
            }

            double meanOnset(const FrameOutputs& outputs, const std::vector<double>& candidates) const
            {
                double sum = 0.0;

                for(double time : candidates) sum += 1.0 / (1.0 + std::exp(-outputs.Logit(frameOf(time), config::OUT_NOTE)));

                return candidates.empty() ? 0.0 : sum / static_cast<double>(candidates.size());
            }

            bool sameVariant(double startMs, double endMs, double lagMs) const
            {
                return variantAt(startMs) == variantAt(startMs - lagMs) && variantAt(endMs - 1.0) == variantAt(endMs - 1.0 - lagMs);
            }

            void repeatRhythm(const FrameOutputs& outputs)
            {
                const std::vector<double> bars = BarLines(sections, song.DurationMs());
                int repeated = 0;

                for(size_t b = 0; b + 1 < bars.size();)
                {
                    const double barMs = SectionAt(sections, bars[b]).BeatMs() * SectionAt(sections, bars[b]).Meter;
                    const size_t count = static_cast<size_t>(std::clamp(static_cast<int>(SPAN_LIMIT_MS / barMs), 1, MAX_SPAN_BARS));
                    const double startMs = bars[b];
                    const double endMs = b + count < bars.size() ? bars[b + count] : song.DurationMs();
                    b += count;
                    const double lagMs = repeatLagMs(frameOf(startMs), frameOf(endMs - 1.0), startMs);

                    if(lagMs <= 0.0 || startMs - lagMs < 0.0 || !sameVariant(startMs, endMs, lagMs)) continue;

                    const auto first = std::ranges::lower_bound(times, startMs - 1.0);
                    const auto last = std::ranges::lower_bound(times, endMs - 1.0);
                    const std::vector<double> current(first, last);
                    std::vector<double> copied;

                    for(auto source = std::ranges::lower_bound(times, startMs - lagMs - 1.0); source != times.end() && *source < endMs - lagMs - 1.0; ++source) copied.push_back(SnapToGrid(*source + lagMs, sections, 8));

                    const double countRatio = static_cast<double>(copied.size()) / static_cast<double>(std::max<size_t>(current.size(), 1));

                    if(copied.empty() || copied == current || std::abs(std::log(countRatio)) > std::log(RHYTHM_COUNT_RATIO) || meanOnset(outputs, copied) < RHYTHM_REPEAT_RATIO * meanOnset(outputs, current)) continue;

                    const auto at = times.erase(first, last);
                    times.insert(at, copied.begin(), copied.end());
                    ++repeated;
                }

                if(repeated > 0) log(std::format("[rhythm] {} repeated passage(s) take the rhythm of their first occurrence ({} notes now)", repeated, times.size()));
            }

            PlacementSettings placementSettings() const
            {
                PlacementSettings settings;
                settings.Temperature = temperatureFor(options.Creativity);
                settings.SliderMultiplier = options.SliderMultiplier.value_or(prior.SliderMultiplier);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
                settings.Extended = predictor.PredictsDescriptors();
                settings.Prototypes = pack.Prototypes();
                return settings;
            }

            NoteSlot slotFor(size_t index) const
            {
                const Variant& variant = variants[variantAt(times[index])];
                const double energy = song.Music.empty() ? 0.0 : song.Music[frameOf(times[index])].RelativeEnergy / pack::RELATIVE_ENERGY_SCALE;
                const double scale = std::clamp(1.0 + ENERGY_TEMPERATURE * variant.Creativity * energy, 0.8, 1.25) * temperatureFor(variant.Creativity) / temperatureFor(options.Creativity);
                return {times[index], index + 1 < times.size() ? times[index + 1] : song.DurationMs(), scale};
            }

            PlacementContext contextBefore(size_t index) const
            {
                PlacementContext context;

                for(size_t i = 0; i < index; ++i) context = Advance(context, notes[i]);

                return context;
            }

            void placeAll()
            {
                const PlacementSettings settings = placementSettings();
                const std::vector<int> levels = metricLevels();
                const int rounds = std::clamp(options.PlacementRounds, 1, config::N_METRIC_LEVELS);
                std::vector<char> committed(times.size(), 0);
                notes.assign(times.size(), PlacedNote{});

                for(int round = 0; round < rounds; ++round)
                {
                    const FrameOutputs outputs = round == 0 ? passOutputs(Content::Placeholders, {false, true, false, 0u}) : draftOutputs(committed);
                    resampleOpen(outputs, committed, settings);
                    const int level = (round + 1) * config::N_METRIC_LEVELS / rounds - 1;
                    long fixed = 0;

                    for(size_t i = 0; i < times.size(); ++i)
                    {
                        if(levels[i] <= level) committed[i] = 1;

                        fixed += committed[i];
                    }

                    log(std::format("[placement] round {}/{}: {} of {} objects fixed (metric level <= {})", round + 1, rounds, fixed, notes.size(), level));
                }
            }

            std::vector<int> metricLevels() const
            {
                std::vector<int> levels;
                levels.reserve(times.size());

                for(double time : times)
                {
                    if(sections.empty())
                    {
                        levels.push_back(config::N_METRIC_LEVELS - 1);
                        continue;
                    }

                    const TempoSection& section = SectionAt(sections, time);
                    levels.push_back(kernels::MetricLevelHost(section.BeatMs(), section.OffsetMs, section.Meter, time));
                }

                return levels;
            }

            void resampleOpen(const FrameOutputs& outputs, const std::vector<char>& committed, const PlacementSettings& settings)
            {
                PlacementContext context;

                for(size_t i = 0; i < times.size(); ++i)
                {
                    if(!committed[i]) notes[i] = PlaceNote(outputs.Row(frameOf(times[i])), context, slotFor(i), sections, settings, random);

                    context = Advance(context, notes[i]);
                }
            }

            pack::EncodedDiff encodeDraft(size_t variantIndex, const std::vector<char>& committed) const
            {
                pack::EncodedDiff diff = encode(Content::Placed, variantIndex);
                std::vector<uint32_t> hidden;

                for(size_t i = 0; i < notes.size(); ++i)
                {
                    if(!committed[i]) hidden.push_back(static_cast<uint32_t>(pack::MsToFrame(notes[i].Object.TimeMs)));
                }

                for(pack::NoteEvent& event : diff.Events) event.Flags |= std::ranges::binary_search(hidden, event.Frame) ? pack::FLAG_DRAFT_HIDDEN : 0;

                return diff;
            }

            FrameOutputs draftOutputs(const std::vector<char>& committed)
            {
                const PassMode mode{false, true, false, 0u};
                FrameOutputs outputs = predictor.RunSong(encodeDraft(0, committed), mode, 1.0f);

                for(const VariantRun& run : runs) predictor.RunRange(encodeDraft(run.VariantIndex, committed), mode, 1.0f, run.FirstFrame, run.EndFrame, outputs);

                return outputs;
            }

            void loadEdit()
            {
                const std::string text = readText(*options.EditPath);
                editMap = osu::ParseBeatmap(text);

                if(editMap->Mode != 0) throw std::runtime_error(std::format("{} is not an osu!standard map", options.EditPath->string()));
                if(editMap->HitObjects.empty()) throw std::runtime_error(std::format("{} has no hit objects", options.EditPath->string()));

                editTitle = metadataValue(text, "Title");
                editArtist = metadataValue(text, "Artist");
                editVersion = metadataValue(text, "Version");
                prior.CircleSize = editMap->CircleSize;
                prior.ApproachRate = editMap->ApproachRate;
                prior.OverallDifficulty = editMap->OverallDifficulty;
                prior.HpDrainRate = editMap->HpDrainRate;
                prior.SliderMultiplier = editMap->SliderMultiplier;
                prior.SliderTickRate = editMap->SliderTickRate;
                const pack::EncodedDiff diff = pack::EncodeDiff(*editMap, song.Frames);
                Variant& variant = variants.front();
                variant.Info = diff.Info;
                variant.Density = options.Density.value_or(diff.Record.Density);
                variant.Style[config::STYLE_SLIDERS] = static_cast<float>(options.SliderShare.value_or(diff.Record.Style[config::STYLE_SLIDERS]));
                variant.Style[config::STYLE_TRIPLETS] = static_cast<float>(options.TripletShare.value_or(diff.Record.Style[config::STYLE_TRIPLETS]));
                variant.Style[config::STYLE_STREAMS] = static_cast<float>(options.StreamShare.value_or(diff.Record.Style[config::STYLE_STREAMS]));
                variant.Style[config::STYLE_SPACING] = static_cast<float>(options.SpacingPx ? *options.SpacingPx / config::STYLE_SPACING_PX : diff.Record.Style[config::STYLE_SPACING]);
                log(std::format("[edit] {} [{}]: {} objects", options.EditPath->filename().string(), editVersion, editMap->HitObjects.size()));
            }

            void loadEditTiming()
            {
                bool inKiai = false;

                for(const osu::TimingPoint& point : editMap->TimingPoints)
                {
                    if(point.Uninherited && point.BeatLength > 0.0) sections.push_back({sections.empty() ? 0.0 : point.OffsetMs, 60000.0 / point.BeatLength, point.OffsetMs, std::max(1, point.Meter)});

                    if(point.Kiai() == inKiai) continue;

                    inKiai = point.Kiai();

                    if(inKiai) kiai.push_back({point.OffsetMs, song.DurationMs()});
                    else kiai.back().EndMs = point.OffsetMs;
                }

                report.Sections = sections;
                log(std::format("[timing] {} red line(s) and {} kiai section(s) from the map", sections.size(), kiai.size()));
            }

            PlacedNote noteFromObject(const osu::HitObject& object) const
            {
                PlacedNote note;
                note.Object = object;
                note.ExitX = object.X;
                note.ExitY = object.Y;

                if(object.Type != osu::HitType::Slider) return note;

                note.Velocity = editMap->SliderVelocityAt(object.TimeMs);

                if(object.Slides % 2 == 0) return note;

                const std::vector<osu::PathPoint> path = osu::EvaluateSliderPath(object);
                note.ExitX = path.back().X;
                note.ExitY = path.back().Y;
                return note;
            }

            bool editable(double timeMs) const
            {
                return std::ranges::any_of(editRanges, [timeMs](const TimeRange& range) { return range.Contains(timeMs); });
            }

            void buildEditRanges()
            {
                editRanges = options.Regenerate;

                if(options.ContinueFromMs)
                {
                    const double fromMs = *options.ContinueFromMs;
                    const size_t variant = variantAt(fromMs);
                    const std::vector<double> bars = BarLines(sections, song.DurationMs());
                    const size_t next = static_cast<size_t>(std::ranges::upper_bound(bars, fromMs) - bars.begin()) + static_cast<size_t>(std::max(0, options.ContinueBars - 1));
                    const double endMs = variant > 0 ? options.Segments[variant - 1].Range.EndMs : (next < bars.size() ? bars[next] : song.DurationMs());
                    editRanges.push_back({fromMs + 1.0, endMs});
                }

                if(editRanges.empty()) std::ranges::transform(options.Segments, std::back_inserter(editRanges), &Segment::Range);
                if(editRanges.empty()) throw std::runtime_error("--from needs something to rewrite: --regenerate, --continue-from or --segment");

                editRanges = mergedRanges(editRanges);

                for(const TimeRange& range : editRanges) log(std::format("[edit] rewriting {}-{}", FormatTimecode(range.StartMs), FormatTimecode(range.EndMs)));
            }

            bool explicitDensity(const TimeRange& range) const
            {
                const size_t variant = variantAt(range.StartMs);

                if(variant == 0) return false;

                const Segment& segment = options.Segments[variant - 1];
                return segment.Density || segment.Intensity || segment.Descriptors.contains(pack::DescriptorName(pack::DESC_DENSITY));
            }

            std::vector<double> regeneratedTimes(const std::vector<PlacedNote>& locked)
            {
                const FrameOutputs outputs = passOutputs(Content::Timing, {false, false, false, 0u});
                RhythmSettings settings = rhythmSettings();

                for(const TimeRange& range : editRanges)
                {
                    const long count = std::ranges::count_if(editMap->HitObjects, [&](const osu::HitObject& object) { return range.Contains(object.TimeMs); });
                    settings.Regions.push_back({frameEnd(range.StartMs), frameEnd(range.EndMs), variants[variantAt(range.StartMs)].Density, explicitDensity(range) ? -1 : static_cast<int>(count)});
                }

                std::vector<double> best;
                double bestShared = 2.0;

                for(int attempt = 0; attempt < EDIT_RHYTHM_ATTEMPTS && bestShared > EDIT_MAX_SHARED_TIMES; ++attempt)
                {
                    settings.LogitNoise = EDIT_RHYTHM_NOISE * attempt;
                    settings.NoiseSeed = static_cast<uint32_t>(random());
                    std::vector<double> fresh;

                    for(double time : PickNoteTimes(outputs, sections, settings).TimesMs)
                    {
                        if(editable(time) && !clashes(locked, time)) fresh.push_back(time);
                    }

                    const double shared = sharedTimeShare(fresh);

                    if(shared >= bestShared) continue;

                    bestShared = shared;
                    best = std::move(fresh);
                }

                log(std::format("[edit] new rhythm: {:.0f} % of its notes fall on a time the old map already used", 100.0 * std::min(bestShared, 1.0)));
                return best;
            }

            const PlacedNote* originalAt(int timeMs) const
            {
                const auto found = std::ranges::lower_bound(editOriginal, timeMs - 1, {}, [](const PlacedNote& note) { return note.Object.TimeMs; });
                return found != editOriginal.end() && found->Object.TimeMs <= timeMs + 1 ? &*found : nullptr;
            }

            double sharedTimeShare(const std::vector<double>& fresh) const
            {
                if(fresh.empty()) return 1.0;

                const long shared = std::ranges::count_if(fresh, [&](double time) { return originalAt(static_cast<int>(std::lround(time))) != nullptr; });
                return static_cast<double>(shared) / static_cast<double>(fresh.size());
            }

            double movedFromOriginal(const std::vector<PlacedNote>& chain) const
            {
                double moved = 0.0;

                for(const PlacedNote& note : chain)
                {
                    const PlacedNote* old = originalAt(note.Object.TimeMs);
                    moved += !old || old->Object.Type != note.Object.Type ? EDIT_NEW_NOTE_PX : std::hypot(old->Object.X - note.Object.X, old->Object.Y - note.Object.Y);
                }

                return chain.empty() ? 0.0 : moved / static_cast<double>(chain.size());
            }

            bool clashes(const std::vector<PlacedNote>& locked, double timeMs) const
            {
                const double gapMs = rhythmSettings().MinimumGapBeats * SectionAt(sections, timeMs).BeatMs() - 1.0;
                const auto after = std::ranges::lower_bound(locked, timeMs, {}, [](const PlacedNote& note) { return static_cast<double>(note.Object.TimeMs); });

                if(after != locked.end() && after->Object.TimeMs - timeMs < gapMs) return true;
                if(after == locked.begin()) return false;

                const PlacedNote& before = *std::prev(after);
                return timeMs - objectEndMs(before.Object, before.Velocity) < gapMs;
            }

            void regenerateEdits()
            {
                buildEditRanges();
                std::vector<PlacedNote> original;

                for(const osu::HitObject& object : editMap->HitObjects) original.push_back(noteFromObject(object));

                std::ranges::stable_sort(original, {}, [](const PlacedNote& note) { return note.Object.TimeMs; });
                editOriginal = original;
                notes = original;
                times.clear();
                std::ranges::transform(notes, std::back_inserter(times), [](const PlacedNote& note) { return static_cast<double>(note.Object.TimeMs); });
                const double speedLimit = maximumSpeed();
                std::vector<PlacedNote> locked;
                std::vector<double> fresh;

                for(const PlacedNote& note : original)
                {
                    if(!editable(note.Object.TimeMs)) locked.push_back(note);
                    else if(options.KeepRhythm) fresh.push_back(note.Object.TimeMs);
                }

                if(!options.KeepRhythm) fresh = regeneratedTimes(locked);

                mergeEditNotes(locked, fresh);
                log(std::format("[edit] {} notes kept, {} notes to place ({})", locked.size(), fresh.size(), options.KeepRhythm ? "same rhythm" : "new rhythm"));

                for(const TimeRange& range : editRanges) regenerateRange(range, speedLimit);

                log(std::format("[edit] {} notes placed, heads {:.0f} px away from the old notes on average (new or retyped notes count {:.0f} px)", editPlaced, editPlaced > 0 ? editMovedPx / editPlaced : 0.0, EDIT_NEW_NOTE_PX));
            }

            void mergeEditNotes(const std::vector<PlacedNote>& locked, const std::vector<double>& fresh)
            {
                notes.clear();
                times.clear();
                size_t k = 0;

                for(double time : fresh)
                {
                    for(; k < locked.size() && locked[k].Object.TimeMs < time; ++k) notes.push_back(locked[k]);

                    PlacedNote placeholder;
                    placeholder.Object.TimeMs = static_cast<int>(std::lround(time));
                    placeholder.ExitX = placeholder.Object.X;
                    placeholder.ExitY = placeholder.Object.Y;
                    notes.push_back(placeholder);
                }

                notes.insert(notes.end(), locked.begin() + static_cast<long>(k), locked.end());

                for(const PlacedNote& note : notes) times.push_back(note.Object.TimeMs);
            }

            void regenerateRange(const TimeRange& range, double speedLimit)
            {
                const size_t first = static_cast<size_t>(std::ranges::lower_bound(times, range.StartMs) - times.begin());
                const size_t end = static_cast<size_t>(std::ranges::lower_bound(times, range.EndMs) - times.begin());

                for(size_t i = first; i < end;)
                {
                    const double limitMs = std::min(SPAN_LIMIT_MS, MAX_SPAN_BARS * SectionAt(sections, times[i]).BeatMs() * SectionAt(sections, times[i]).Meter);
                    size_t last = i + 1;

                    while(last < end && times[last] - times[i] < limitMs) ++last;

                    regenerateChunk(i, last, end, speedLimit);
                    i = last;
                }
            }

            void regenerateChunk(size_t first, size_t last, size_t rangeEnd, double speedLimit)
            {
                const int firstFrame = frameOf(times[first]);
                const int lastFrame = frameOf(times[last - 1]);
                const int start = std::clamp((firstFrame + lastFrame) / 2 - config::WINDOW_SIZE / 2, 0, std::max(0, song.Frames - config::WINDOW_SIZE));
                const int maskEnd = std::min(start + config::WINDOW_SIZE, frameOf(times[rangeEnd - 1]) + 1);
                const Span span{first, last, {static_cast<uint32_t>(start), 1.0f, static_cast<uint32_t>(firstFrame), static_cast<uint32_t>(maskEnd)}};
                const std::vector<FrameOutputs> outputs = predictor.RunWindows(encode(Content::Placed, variantAt(times[first])), {false, true, false, 0u}, std::span(&span.Request, 1));
                const bool checkNext = last == rangeEnd;
                std::tuple<bool, bool, double> bestKey{false, false, -1e18};
                double bestMoved = 0.0;
                std::vector<PlacedNote> best;

                for(int c = 0; c < options.Candidates; ++c)
                {
                    std::vector<PlacedNote> chain = sampleChain(outputs.front(), span, EDIT_MIN_CREATIVITY);
                    const double moved = movedFromOriginal(chain);
                    const bool distinct = moved >= EDIT_MIN_MOVE_PX;
                    const std::tuple<bool, bool, double> key{!checkNext || reachesNext(chain, span, speedLimit), distinct, distinct ? scoreChain(outputs.front(), span, chain) : moved};

                    if(!best.empty() && key <= bestKey) continue;

                    bestKey = key;
                    bestMoved = moved;
                    best = std::move(chain);
                }

                editMovedPx += bestMoved * static_cast<double>(best.size());
                editPlaced += static_cast<int>(best.size());
                std::ranges::copy(best, notes.begin() + static_cast<long>(first));
            }

            double maximumSpeed() const
            {
                std::vector<double> speeds;

                for(size_t i = 1; i < notes.size(); ++i)
                {
                    const double gap = std::max(1.0, times[i] - times[i - 1]);
                    speeds.push_back(std::hypot(notes[i].Object.X - notes[i - 1].ExitX, notes[i].Object.Y - notes[i - 1].ExitY) / gap);
                }

                if(speeds.empty()) return 1e9;

                std::ranges::sort(speeds);
                return SPEED_MARGIN * speeds[static_cast<size_t>(SPEED_PERCENTILE * (speeds.size() - 1))];
            }

            bool reviewable(size_t first, size_t last) const
            {
                if(!editMap) return true;

                return std::ranges::any_of(editRanges, [&](const TimeRange& range) { return range.Contains(times[first]) && range.Contains(times[last - 1]); });
            }

            std::vector<Span> spans(int round) const
            {
                const std::vector<double> bars = BarLines(sections, song.DurationMs());
                std::vector<Span> result;
                const size_t offset = static_cast<size_t>((round % 2) * MAX_SPAN_BARS / 2);

                for(size_t b = offset; b < bars.size();)
                {
                    const double barMs = SectionAt(sections, bars[b]).BeatMs() * SectionAt(sections, bars[b]).Meter;
                    const size_t count = static_cast<size_t>(std::clamp(static_cast<int>(SPAN_LIMIT_MS / barMs), 1, MAX_SPAN_BARS));
                    const double startMs = bars[b];
                    const double endMs = b + count < bars.size() ? bars[b + count] : song.DurationMs();
                    const size_t first = static_cast<size_t>(std::ranges::lower_bound(times, startMs - 1.0) - times.begin());
                    const size_t last = static_cast<size_t>(std::ranges::lower_bound(times, endMs - 1.0) - times.begin());
                    b += count;

                    if(last - first < 2 || !reviewable(first, last)) continue;

                    const int firstFrame = frameOf(times[first]);
                    const int lastFrame = frameOf(times[last - 1]);
                    const int start = std::clamp((firstFrame + lastFrame) / 2 - config::WINDOW_SIZE / 2, 0, std::max(0, song.Frames - config::WINDOW_SIZE));

                    if(lastFrame - start >= config::WINDOW_SIZE || firstFrame < start) continue;

                    result.push_back({first, last, {static_cast<uint32_t>(start), 1.0f, static_cast<uint32_t>(firstFrame), static_cast<uint32_t>(lastFrame + 1)}});
                }

                return result;
            }

            std::vector<FrameOutputs> runSpans(const std::vector<Span>& work)
            {
                std::vector<FrameOutputs> outputs(work.size(), FrameOutputs(0, 0));

                for(size_t variant = 0; variant < variants.size(); ++variant)
                {
                    std::vector<size_t> members;
                    std::vector<WindowRequest> requests;

                    for(size_t k = 0; k < work.size(); ++k)
                    {
                        if(variantAt(times[work[k].First]) != variant) continue;

                        members.push_back(k);
                        requests.push_back(work[k].Request);
                    }

                    if(requests.empty()) continue;

                    std::vector<FrameOutputs> results = predictor.RunWindows(encode(Content::Placed, variant), {false, true, false, 0u}, requests);

                    for(size_t m = 0; m < members.size(); ++m) outputs[members[m]] = std::move(results[m]);
                }

                return outputs;
            }

            const float* rowOf(const FrameOutputs& outputs, const Span& span, size_t index) const
            {
                return outputs.Row(frameOf(times[index]) - static_cast<int>(span.Request.Start));
            }

            double scoreChain(const FrameOutputs& outputs, const Span& span, const std::vector<PlacedNote>& chain) const
            {
                PlacementContext context = contextBefore(span.First);
                double score = 0.0;

                for(size_t k = 0; k < chain.size(); ++k)
                {
                    score += ScoreNote(rowOf(outputs, span, span.First + k), context, chain[k]);
                    context = Advance(context, chain[k]);
                }

                return score / static_cast<double>(chain.size());
            }

            std::vector<PlacedNote> sampleChain(const FrameOutputs& outputs, const Span& span, double minimumCreativity = 0.0)
            {
                PlacementSettings settings = placementSettings();
                settings.Temperature = std::max(settings.Temperature, temperatureFor(minimumCreativity));
                PlacementContext context = contextBefore(span.First);
                std::vector<PlacedNote> chain;

                for(size_t i = span.First; i < span.Last; ++i)
                {
                    chain.push_back(PlaceNote(rowOf(outputs, span, i), context, slotFor(i), sections, settings, random));
                    context = Advance(context, chain.back());
                }

                return chain;
            }

            bool reachesNext(const std::vector<PlacedNote>& chosen, const Span& span, double speedLimit) const
            {
                if(span.Last >= notes.size()) return true;

                const PlacedNote& last = chosen.back();
                const double gap = std::max(1.0, times[span.Last] - times[span.Last - 1]);
                return std::hypot(notes[span.Last].Object.X - last.ExitX, notes[span.Last].Object.Y - last.ExitY) / gap <= speedLimit;
            }

            double repeatLagMs(int firstFrame, int lastFrame, double anchorMs) const
            {
                if(song.Music.empty() || lastFrame < firstFrame) return -1.0;

                double confidence = 0.0;
                std::vector<double> lags;

                for(int t = firstFrame; t <= lastFrame; ++t)
                {
                    confidence += song.Music[t].RepeatConfidence / 255.0;
                    lags.push_back(song.Music[t].RepeatLag);
                }

                std::ranges::sort(lags);
                const double lagMs = lags[lags.size() / 2] * pack::MUSIC_BLOCK_FRAMES * config::FRAME_DT_MS;
                const double barMs = SectionAt(sections, anchorMs).BeatMs() * SectionAt(sections, anchorMs).Meter;
                const double bars = std::round(lagMs / barMs);

                if(confidence / (lastFrame - firstFrame + 1) < PATTERN_CONFIDENCE || bars < 1.0) return -1.0;

                return bars * barMs;
            }

            double repeatLagMs(const Span& span) const
            {
                return repeatLagMs(frameOf(times[span.First]), frameOf(times[span.Last - 1]), times[span.First]);
            }

            std::vector<size_t> sourceNotes(const Span& span, double lagMs) const
            {
                const double tolerance = SectionAt(sections, times[span.First]).BeatMs() / 8.0;
                const auto firstSource = std::ranges::lower_bound(times, times[span.First] - lagMs - tolerance);
                const auto lastSource = std::ranges::upper_bound(times, times[span.Last - 1] - lagMs + tolerance);
                std::vector<size_t> sources;

                if(lastSource - firstSource != static_cast<long>(span.Last - span.First)) return sources;

                for(size_t i = span.First; i < span.Last; ++i)
                {
                    const size_t j = static_cast<size_t>(firstSource - times.begin()) + (i - span.First);

                    if(j >= span.First || std::abs(times[j] + lagMs - times[i]) > tolerance) return {};

                    sources.push_back(j);
                }

                return sources;
            }

            std::vector<PlacedNote> transformedPattern(const Span& span, const std::vector<size_t>& sources, int transform) const
            {
                const bool flipX = (transform & 1) != 0;
                const bool flipY = (transform & 2) != 0;
                auto moveX = [flipX](double x) {
                    return flipX ? config::OSU_X_MAX - x : x;
                };
                auto moveY = [flipY](double y) {
                    return flipY ? config::OSU_Y_MAX - y : y;
                };
                std::vector<PlacedNote> chain;

                for(size_t k = 0; k < sources.size(); ++k)
                {
                    const size_t i = span.First + k;
                    PlacedNote note = notes[sources[k]];
                    const int shift = static_cast<int>(std::lround(times[i])) - note.Object.TimeMs;
                    note.Object.TimeMs += shift;
                    note.Object.EndTimeMs += note.Object.Type == osu::HitType::Spinner ? shift : 0;
                    note.Object.X = static_cast<int>(std::lround(moveX(note.Object.X)));
                    note.Object.Y = static_cast<int>(std::lround(moveY(note.Object.Y)));
                    note.ExitX = moveX(note.ExitX);
                    note.ExitY = moveY(note.ExitY);

                    for(osu::ControlPoint& point : note.Object.ControlPoints) point = {moveX(point.X), moveY(point.Y)};

                    if(objectEndMs(note.Object, note.Velocity) > slotFor(i).NextTimeMs - SectionAt(sections, times[i]).BeatMs() / 8.0) return {};

                    chain.push_back(std::move(note));
                }

                return chain;
            }

            double objectEndMs(const osu::HitObject& object, double velocity) const
            {
                if(object.Type == osu::HitType::Spinner) return object.EndTimeMs;
                if(object.Type != osu::HitType::Slider) return object.TimeMs;

                return object.TimeMs + object.Length * std::max(1, object.Slides) / (placementSettings().SliderMultiplier * 100.0 * velocity) * SectionAt(sections, object.TimeMs).BeatMs();
            }

            bool reusePattern(const FrameOutputs& outputs, const Span& span, double currentScore, double speedLimit)
            {
                const double lagMs = repeatLagMs(span);

                if(lagMs <= 0.0 || variantAt(times[span.First]) != variantAt(times[span.First] - lagMs)) return false;

                const std::vector<size_t> sources = sourceNotes(span, lagMs);

                if(sources.empty()) return false;

                double bestScore = currentScore - PATTERN_TOLERANCE;
                std::vector<PlacedNote> best;

                for(int transform = 0; transform < PATTERN_TRANSFORMS; ++transform)
                {
                    std::vector<PlacedNote> chain = transformedPattern(span, sources, transform);

                    if(chain.empty() || !reachesNext(chain, span, speedLimit)) continue;

                    const double score = scoreChain(outputs, span, chain);

                    if(score <= bestScore) continue;

                    bestScore = score;
                    best = std::move(chain);
                }

                if(best.empty()) return false;

                std::ranges::copy(best, notes.begin() + static_cast<long>(span.First));
                return true;
            }

            bool rewriteTypical(const FrameOutputs& outputs, const Span& span, double currentScore, double typicalScore, double speedLimit)
            {
                double bestDistance = 1e18;
                std::vector<PlacedNote> best;

                for(int c = 1; c < options.Candidates; ++c)
                {
                    std::vector<PlacedNote> chain = sampleChain(outputs, span);
                    const double score = scoreChain(outputs, span, chain);

                    if(score < currentScore + MINIMUM_GAIN || !reachesNext(chain, span, speedLimit) || std::abs(score - typicalScore) >= bestDistance) continue;

                    bestDistance = std::abs(score - typicalScore);
                    best = std::move(chain);
                }

                if(best.empty()) return false;

                std::ranges::copy(best, notes.begin() + static_cast<long>(span.First));
                return true;
            }

            static double percentile(std::vector<double> values, double fraction)
            {
                std::ranges::sort(values);
                return values[static_cast<size_t>(fraction * static_cast<double>(values.size() - 1))];
            }

            void review(int round)
            {
                const std::vector<Span> work = spans(round);

                if(work.empty()) return;

                const std::vector<FrameOutputs> outputs = runSpans(work);
                const double speedLimit = maximumSpeed();
                std::vector<double> scores;

                for(size_t k = 0; k < work.size(); ++k) scores.push_back(scoreChain(outputs[k], work[k], {notes.begin() + static_cast<long>(work[k].First), notes.begin() + static_cast<long>(work[k].Last)}));

                const double weakScore = percentile(scores, WEAK_SEGMENT_FRACTION);
                const double typicalScore = percentile(scores, 0.5);
                int rewritten = 0;
                int patterns = 0;

                for(size_t k = 0; k < work.size(); ++k)
                {
                    if(reusePattern(outputs[k], work[k], scores[k], speedLimit))
                    {
                        ++patterns;
                        continue;
                    }

                    if(scores[k] < weakScore && rewriteTypical(outputs[k], work[k], scores[k], typicalScore, speedLimit)) ++rewritten;
                }

                report.ReviewedSpans += static_cast<int>(work.size());
                report.ImprovedSpans += rewritten;
                report.ReusedPatterns += patterns;
                log(std::format("[review] round {}: {} segments read again, {} weak ones rewritten, {} repeated patterns reused", round + 1, work.size(), rewritten, patterns));
            }

            void count()
            {
                for(const PlacedNote& note : notes)
                {
                    report.Circles += note.Object.Type == osu::HitType::Circle ? 1 : 0;
                    report.Sliders += note.Object.Type == osu::HitType::Slider ? 1 : 0;
                    report.Spinners += note.Object.Type == osu::HitType::Spinner ? 1 : 0;
                }
            }

            void write()
            {
                count();
                const std::string title = !options.Title.empty() ? options.Title : (!editTitle.empty() ? editTitle : song.AudioPath.stem().string());
                const std::string artist = !options.Artist.empty() ? options.Artist : (!editArtist.empty() ? editArtist : DEFAULT_ARTIST);
                osu::Beatmap map = beatmap(Content::Placed);
                osu::EmbedFingerprint(map, osu::AudioKey(song.AudioBytes), [this](int timeMs) { return !editMap || editable(timeMs); });
                osu::BeatmapMetadata metadata;
                metadata.Title = title;
                metadata.Artist = artist;
                metadata.PreviewTimeMs = static_cast<int>(kiai.empty() ? PREVIEW_FRACTION * song.DurationMs() : kiai.front().StartMs);
                const std::string text = osu::FormatBeatmap(map, metadata);
                std::filesystem::create_directories(options.OutputDirectory);
                report.OsuPath = options.OutputDirectory / osu::SafeFileName(std::format("{} - {} ({}) [{}].osu", artist, title, map.Creator, map.Version));
                std::ofstream(report.OsuPath, std::ios::binary) << text;
                const std::filesystem::path audioCopy = options.OutputDirectory / song.AudioPath.filename();

                if(!std::filesystem::exists(audioCopy)) std::filesystem::copy_file(song.AudioPath, audioCopy);

                log(std::format("[write] {}", report.OsuPath.string()));

                if(!options.WriteOsz) return;

                report.OszPath = options.OutputDirectory / osu::SafeFileName(std::format("{} - {}.osz", artist, title));
                const std::vector<std::byte> beatmapBytes(reinterpret_cast<const std::byte*>(text.data()), reinterpret_cast<const std::byte*>(text.data()) + text.size());
                const std::vector<osu::OszEntry> entries{{song.AudioPath.filename().string(), song.AudioBytes}, {report.OsuPath.filename().string(), beatmapBytes}};
                osu::WriteOsz(report.OszPath, entries);
                log(std::format("[write] {}", report.OszPath.string()));
            }
        };
    }

    GenerateReport Generate(const GenerateOptions& options, const ProgressLog& log)
    {
        Session session(options, log);
        return session.Run();
    }
}
