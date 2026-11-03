#include <osu/BeatmapWriter.hpp>
#include <osu/OszWriter.hpp>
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

        class Session
        {
            public:
            Session(const GenerateOptions& generateOptions, const ProgressLog& progress)
                : options(generateOptions), log(progress), pack(generateOptions.PackDirectory), prior(PriorForStars(pack, generateOptions.Stars)), song(LoadSong(generateOptions.AudioPath, pack.Statistics())), predictor(generateOptions.CheckpointPath, song, generateOptions.Batch), random(generateOptions.Seed)
            {
                density = options.Density.value_or(prior.Density);
                prior.Style[config::STYLE_SLIDERS] = static_cast<float>(options.SliderShare.value_or(prior.Style[config::STYLE_SLIDERS]));
                prior.Style[config::STYLE_TRIPLETS] = static_cast<float>(options.TripletShare.value_or(prior.Style[config::STYLE_TRIPLETS]));
                prior.Style[config::STYLE_STREAMS] = static_cast<float>(options.StreamShare.value_or(prior.Style[config::STYLE_STREAMS]));
                prior.Style[config::STYLE_SPACING] = static_cast<float>(options.SpacingPx ? *options.SpacingPx / config::STYLE_SPACING_PX : prior.Style[config::STYLE_SPACING]);
                log(std::format("[song] {} : {:.1f} s, {} frames; prior from {} difficulties near {:.2f} stars", song.AudioPath.filename().string(), song.DurationMs() / 1000.0, song.Frames, prior.Samples, options.Stars));
                initialiseInfo();
                logStyle("star prior");
            }

            void logStyle(const char* source) const
            {
                log(std::format("[style] {}: density {:.2f} notes/beat, sliders {:.0f} %, triplets {:.0f} %, streams {:.0f} %, spacing {:.0f} px", source, density, 100.0 * prior.Style[config::STYLE_SLIDERS], 100.0 * prior.Style[config::STYLE_TRIPLETS], 100.0 * prior.Style[config::STYLE_STREAMS], prior.Style[config::STYLE_SPACING] * config::STYLE_SPACING_PX));

                if(!predictor.PredictsDescriptors()) return;

                std::string line;

                for(int k = config::N_LEGACY_KNOBS; k < config::N_DESCRIPTORS; ++k) line += std::format("{}{} {:.2f}", line.empty() ? "" : ", ", pack::DescriptorName(k), info.Descriptors[k] / 255.0);

                log("[style] " + line);
            }

            int knobRow(int knob) const
            {
                return knob < config::N_KNOBS ? config::OUT_KNOBS + knob * config::N_KNOB_BINS : config::OUT_DESCRIPTORS + (knob - config::N_KNOBS) * config::N_KNOB_BINS;
            }

            double chooseKnob(const FrameOutputs& outputs, int knob)
            {
                std::array<double, config::N_KNOB_BINS> distribution{};

                for(int t = 0; t < outputs.Frames(); ++t)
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
                double below = 0.0;

                for(int k = 0; k < config::N_KNOB_BINS; ++k)
                {
                    const double mass = distribution[k] / outputs.Frames();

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

            void setDescriptor(int knob, double value)
            {
                info.Descriptors[knob] = static_cast<uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));

                if(knob == 0) density = value * config::DENSITY_MAX;
                if(knob > 0 && knob < config::N_LEGACY_KNOBS) prior.Style[knob - 1] = static_cast<float>(value);
            }

            void initialiseInfo()
            {
                setDescriptor(0, density / config::DENSITY_MAX);

                for(int k = 0; k < config::N_STYLE; ++k) setDescriptor(1 + k, prior.Style[k]);

                for(const auto& [name, value] : options.Descriptors)
                {
                    for(int k = 0; k < config::N_DESCRIPTORS; ++k)
                    {
                        if(name == pack::DescriptorName(k)) setDescriptor(k, value);
                    }
                }

                std::vector<pack::TagVote> votes;

                for(const std::string& tag : options.Tags)
                {
                    for(int t = 0; t < config::N_TAGS; ++t)
                    {
                        if(tag == pack::TagName(t)) votes.push_back({config::TAG_IDS[t], 1});
                    }
                }

                pack::ApplyTagVotes(info, votes);
            }

            void predictStyle(const FrameOutputs& outputs)
            {
                if(!predictor.PredictsKnobs()) return;

                const int count = predictor.PredictsDescriptors() ? config::N_DESCRIPTORS : config::N_KNOBS;

                for(int k = 0; k < count; ++k)
                {
                    if(!userDescriptor(k)) setDescriptor(k, chooseKnob(outputs, k));
                }

                report.StyleFromMusic = true;
                logStyle("read from the music");
            }

            GenerateReport Run()
            {
                detectTiming();
                pickRhythm();
                placeAll();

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
            double density = 1.6;
            pack::DiffInfo info{};
            std::vector<TempoSection> sections;
            std::vector<KiaiRange> kiai;
            std::vector<double> times;
            std::vector<PlacedNote> notes;
            GenerateReport report;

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

            osu::Beatmap beatmap(Content content) const
            {
                osu::Beatmap map;
                map.AudioFilename = song.AudioPath.filename().string();
                map.Creator = options.Creator;
                map.Version = options.Version.empty() ? std::format("AI {:.1f}★", options.Stars) : options.Version;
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

            pack::EncodedDiff encode(Content content) const
            {
                pack::EncodedDiff diff = pack::EncodeDiff(beatmap(content), song.Frames);
                diff.Record.Density = static_cast<float>(density);
                diff.Record.StarRating = static_cast<float>(options.Stars);
                std::ranges::copy(prior.Style, diff.Record.Style);
                diff.Info = info;
                return diff;
            }

            int frameOf(double timeMs) const
            {
                return std::clamp(pack::MsToFrame(timeMs), 0, song.Frames - 1);
            }

            void detectTiming()
            {
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Empty), {true, false, !predictor.PredictsDescriptors(), predictor.PredictsDescriptors() ? hiddenDescriptors() : 0u}, 0.0f);
                predictStyle(outputs);

                if(options.Bpm && options.OffsetMs) sections = {{0.0, *options.Bpm, *options.OffsetMs, 4}};
                else if(options.Bpm) sections = FitTempo(outputs, *options.Bpm);
                else sections = DetectTempo(outputs);

                kiai = DetectKiai(outputs, sections);
                report.Sections = sections;
                report.KiaiRanges = static_cast<int>(kiai.size());

                for(const TempoSection& section : sections) log(std::format("[timing] from {:.0f} ms: {:.2f} BPM, offset {:.0f} ms, {}/4 (tempo head {:.1f} BPM, beat fit {:.3f})", section.StartMs, section.Bpm, section.OffsetMs, section.Meter, section.HeadBpm, section.BeatScore));

                log(std::format("[timing] {} kiai section(s)", kiai.size()));
            }

            void pickRhythm()
            {
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Timing), {false, false, false, 0u}, 0.0f);
                RhythmSettings settings;
                settings.Density = density;
                settings.MinimumGapBeats = options.Stars < 2.0 ? 0.5 : (options.Stars >= 5.5 ? 1.0 / 6.0 : 0.25);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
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

                    if(lagMs <= 0.0 || startMs - lagMs < 0.0) continue;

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
                settings.Temperature = 0.6 + 0.8 * options.Creativity;
                settings.SliderMultiplier = options.SliderMultiplier.value_or(prior.SliderMultiplier);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
                settings.Extended = predictor.PredictsDescriptors();
                settings.Prototypes = pack.Prototypes();
                return settings;
            }

            NoteSlot slotFor(size_t index) const
            {
                const double energy = song.Music.empty() ? 0.0 : song.Music[frameOf(times[index])].RelativeEnergy / pack::RELATIVE_ENERGY_SCALE;
                const double scale = std::clamp(1.0 + ENERGY_TEMPERATURE * options.Creativity * energy, 0.8, 1.25);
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
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Placeholders), {false, true, false, 0u}, 0.0f);
                const PlacementSettings settings = placementSettings();
                PlacementContext context;
                notes.clear();

                for(size_t i = 0; i < times.size(); ++i)
                {
                    notes.push_back(PlaceNote(outputs.Row(frameOf(times[i])), context, slotFor(i), sections, settings, random));
                    context = Advance(context, notes.back());
                }

                log(std::format("[placement] first draft placed ({} objects)", notes.size()));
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

                    if(last - first < 2) continue;

                    const int firstFrame = frameOf(times[first]);
                    const int lastFrame = frameOf(times[last - 1]);
                    const int start = std::clamp((firstFrame + lastFrame) / 2 - config::WINDOW_SIZE / 2, 0, std::max(0, song.Frames - config::WINDOW_SIZE));

                    if(lastFrame - start >= config::WINDOW_SIZE || firstFrame < start) continue;

                    result.push_back({first, last, {static_cast<uint32_t>(start), 1.0f, static_cast<uint32_t>(firstFrame), static_cast<uint32_t>(lastFrame + 1)}});
                }

                return result;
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

            std::vector<PlacedNote> sampleChain(const FrameOutputs& outputs, const Span& span)
            {
                const PlacementSettings settings = placementSettings();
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

                if(lagMs <= 0.0) return false;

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
                std::vector<WindowRequest> requests;

                for(const Span& span : work) requests.push_back(span.Request);

                if(requests.empty()) return;

                const std::vector<FrameOutputs> outputs = predictor.RunWindows(encode(Content::Placed), {false, true, false, 0u}, requests);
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
                const std::string title = options.Title.empty() ? song.AudioPath.stem().string() : options.Title;
                const osu::Beatmap map = beatmap(Content::Placed);
                osu::BeatmapMetadata metadata;
                metadata.Title = title;
                metadata.Artist = options.Artist;
                metadata.PreviewTimeMs = static_cast<int>(kiai.empty() ? PREVIEW_FRACTION * song.DurationMs() : kiai.front().StartMs);
                const std::string text = osu::FormatBeatmap(map, metadata);
                std::filesystem::create_directories(options.OutputDirectory);
                report.OsuPath = options.OutputDirectory / osu::SafeFileName(std::format("{} - {} ({}) [{}].osu", options.Artist, title, options.Creator, map.Version));
                std::ofstream(report.OsuPath, std::ios::binary) << text;
                const std::filesystem::path audioCopy = options.OutputDirectory / song.AudioPath.filename();

                if(!std::filesystem::exists(audioCopy)) std::filesystem::copy_file(song.AudioPath, audioCopy);

                log(std::format("[write] {}", report.OsuPath.string()));

                if(!options.WriteOsz) return;

                report.OszPath = options.OutputDirectory / osu::SafeFileName(std::format("{} - {}.osz", options.Artist, title));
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
