#include <osu/BeatmapWriter.hpp>
#include <osu/OszWriter.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/PackReader.hpp>

#include <algorithm>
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
                log(std::format("[style] density {:.2f} notes/beat, sliders {:.0f} %, triplets {:.0f} %, streams {:.0f} %, spacing {:.0f} px", density, 100.0 * prior.Style[config::STYLE_SLIDERS], 100.0 * prior.Style[config::STYLE_TRIPLETS], 100.0 * prior.Style[config::STYLE_STREAMS], prior.Style[config::STYLE_SPACING] * config::STYLE_SPACING_PX));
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
            std::vector<TempoSection> sections;
            std::vector<KiaiRange> kiai;
            std::vector<double> times;
            std::vector<PlacedNote> notes;
            GenerateReport report;

            bool kiaiAt(double timeMs) const
            {
                return std::ranges::any_of(kiai, [timeMs](const KiaiRange& range) { return timeMs >= range.StartMs - 1.0 && timeMs < range.EndMs - 1.0; });
            }

            std::vector<osu::TimingPoint> timingPoints() const
            {
                std::vector<osu::TimingPoint> points;

                for(const TempoSection& section : sections) points.push_back({section.OffsetMs, section.BeatMs(), section.Meter, 0, 0, static_cast<int>(TIMING_VOLUME), true, kiaiAt(section.OffsetMs) ? 1 : 0});

                for(const KiaiRange& range : kiai)
                {
                    points.push_back({range.StartMs, -100.0, SectionAt(sections, range.StartMs).Meter, 0, 0, static_cast<int>(TIMING_VOLUME), false, 1});
                    points.push_back({range.EndMs, -100.0, SectionAt(sections, range.EndMs).Meter, 0, 0, static_cast<int>(TIMING_VOLUME), false, 0});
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

                if(content != Content::Empty) map.TimingPoints = timingPoints();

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
                return diff;
            }

            int frameOf(double timeMs) const
            {
                return std::clamp(pack::MsToFrame(timeMs), 0, song.Frames - 1);
            }

            void detectTiming()
            {
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Empty), {true, false}, 0.0f);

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
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Timing), {false, false}, 0.0f);
                RhythmSettings settings;
                settings.Density = density;
                settings.MinimumGapBeats = options.Stars < 2.0 ? 0.5 : (options.Stars >= 5.5 ? 1.0 / 6.0 : 0.25);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
                const RhythmResult rhythm = PickNoteTimes(outputs, sections, settings);
                times = rhythm.TimesMs;
                report.Threshold = rhythm.Threshold;
                report.Density = rhythm.ActiveBeats > 0.0 ? times.size() / rhythm.ActiveBeats : 0.0;
                log(std::format("[rhythm] {} notes over {:.0f} active beats (threshold {:.3f})", times.size(), rhythm.ActiveBeats, rhythm.Threshold));
            }

            PlacementSettings placementSettings() const
            {
                PlacementSettings settings;
                settings.Temperature = 0.6 + 0.8 * options.Creativity;
                settings.SliderMultiplier = options.SliderMultiplier.value_or(prior.SliderMultiplier);
                settings.MaxDivisor = options.Stars < 3.0 ? 4 : 8;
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
                const FrameOutputs outputs = predictor.RunSong(encode(Content::Placeholders), {false, true}, 0.0f);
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

            std::vector<PlacedNote> candidate(const FrameOutputs& outputs, const Span& span, bool resample, double& score)
            {
                const PlacementSettings settings = placementSettings();
                PlacementContext context = contextBefore(span.First);
                std::vector<PlacedNote> chosen;
                score = 0.0;

                for(size_t i = span.First; i < span.Last; ++i)
                {
                    const float* row = outputs.Row(frameOf(times[i]) - static_cast<int>(span.Request.Start));
                    chosen.push_back(resample ? PlaceNote(row, context, slotFor(i), sections, settings, random) : notes[i]);
                    score += ScoreNote(row, context, chosen.back());
                    context = Advance(context, chosen.back());
                }

                score /= static_cast<double>(chosen.size());
                return chosen;
            }

            bool reachesNext(const std::vector<PlacedNote>& chosen, const Span& span, double speedLimit) const
            {
                if(span.Last >= notes.size()) return true;

                const PlacedNote& last = chosen.back();
                const double gap = std::max(1.0, times[span.Last] - times[span.Last - 1]);
                return std::hypot(notes[span.Last].Object.X - last.ExitX, notes[span.Last].Object.Y - last.ExitY) / gap <= speedLimit;
            }

            void review(int round)
            {
                const std::vector<Span> work = spans(round);
                std::vector<WindowRequest> requests;

                for(const Span& span : work) requests.push_back(span.Request);

                if(requests.empty()) return;

                const std::vector<FrameOutputs> outputs = predictor.RunWindows(encode(Content::Placed), {false, true}, requests);
                const double speedLimit = maximumSpeed();
                int improved = 0;

                for(size_t k = 0; k < work.size(); ++k)
                {
                    double bestScore = 0.0;
                    std::vector<PlacedNote> best = candidate(outputs[k], work[k], false, bestScore);
                    const double currentScore = bestScore;

                    for(int c = 1; c < options.Candidates; ++c)
                    {
                        double score = 0.0;
                        std::vector<PlacedNote> proposal = candidate(outputs[k], work[k], true, score);

                        if(score <= bestScore || !reachesNext(proposal, work[k], speedLimit)) continue;

                        bestScore = score;
                        best = std::move(proposal);
                    }

                    if(bestScore < currentScore + MINIMUM_GAIN) continue;

                    std::ranges::copy(best, notes.begin() + static_cast<long>(work[k].First));
                    ++improved;
                }

                report.ReviewedSpans += static_cast<int>(work.size());
                report.ImprovedSpans += improved;
                log(std::format("[review] round {}: {} segments read again, {} rewritten", round + 1, work.size(), improved));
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
