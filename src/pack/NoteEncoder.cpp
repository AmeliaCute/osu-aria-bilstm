#include <kernels/HostMath.hpp>
#include <pack/MapDescriptors.hpp>
#include <pack/MapStyle.hpp>
#include <pack/NoteEncoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace osubilstm::pack
{
    namespace
    {
        constexpr int OSU_ADDITION_BITS = 2 | 4 | 8;
        constexpr int MAX_REF_BACK = std::numeric_limits<uint16_t>::max();

        struct HitSoundInfo
        {
            int Additions = 0;
            int NormalSet = 1;
            int AdditionSet = 1;
        };

        int generalSampleSet(const std::string& name)
        {
            if(name.starts_with("Soft")) return 2;
            if(name.starts_with("Drum")) return 3;

            return 1;
        }

        int timingSampleSet(const osu::Beatmap& map, int timeMs)
        {
            int set = 0;

            for(const osu::TimingPoint& point : map.TimingPoints)
            {
                if(point.OffsetMs > timeMs + config::SAMPLE_LENIENCY_MS) break;

                set = point.SampleSet;
            }

            return set;
        }

        void parseSampleSets(const std::string& text, int& normalSet, int& additionSet)
        {
            char* end = nullptr;
            normalSet = static_cast<int>(std::strtol(text.c_str(), &end, 10));
            additionSet = 0;

            if(end == nullptr || *end != ':') return;

            additionSet = static_cast<int>(std::strtol(end + 1, nullptr, 10));
        }

        HitSoundInfo resolveHitSound(const osu::Beatmap& map, const osu::HitObject& object, int generalSet)
        {
            int additions = object.HitSound;
            int normalSet = 0;
            int additionSet = 0;
            parseSampleSets(object.HitSample, normalSet, additionSet);
            const bool slider = object.Type == osu::HitType::Slider;

            if(slider && !object.EdgeSounds.empty()) additions = object.EdgeSounds.front();

            if(slider && !object.EdgeSets.empty())
            {
                int edgeNormal = 0;
                int edgeAddition = 0;
                parseSampleSets(object.EdgeSets.front(), edgeNormal, edgeAddition);

                if(edgeNormal > 0) normalSet = edgeNormal;
                if(edgeAddition > 0) additionSet = edgeAddition;
            }

            const int timingSet = timingSampleSet(map, object.TimeMs);
            HitSoundInfo info;
            info.Additions = additions & OSU_ADDITION_BITS;
            info.NormalSet = normalSet > 0 ? normalSet : timingSet > 0 ? timingSet
                                                                       : generalSet;
            info.AdditionSet = additionSet > 0 ? additionSet : info.NormalSet;
            return info;
        }

        struct SampleDetails
        {
            int Index = 0;
            int Volume = 0;
        };

        SampleDetails parseSampleDetails(const std::string& text)
        {
            SampleDetails details;
            size_t start = 0;

            for(int field = 0; field < 4; ++field)
            {
                const size_t end = text.find(':', start);
                const std::string token = text.substr(start, end == std::string::npos ? std::string::npos : end - start);

                if(field == 2) details.Index = static_cast<int>(std::strtol(token.c_str(), nullptr, 10));
                if(field == 3) details.Volume = static_cast<int>(std::strtol(token.c_str(), nullptr, 10));
                if(end == std::string::npos) break;

                start = end + 1;
            }

            return details;
        }

        SampleDetails timingSampleDetails(const osu::Beatmap& map, int timeMs)
        {
            SampleDetails details{0, 100};

            for(const osu::TimingPoint& point : map.TimingPoints)
            {
                if(point.OffsetMs > timeMs + config::SAMPLE_LENIENCY_MS) break;

                details = {point.SampleIndex, point.Volume};
            }

            return details;
        }

        uint8_t additionBits(int hitSound)
        {
            return static_cast<uint8_t>((hitSound & OSU_ADDITION_BITS) >> 1);
        }

        NoteSound noteSound(const osu::Beatmap& map, const osu::HitObject& object)
        {
            const SampleDetails own = parseSampleDetails(object.HitSample);
            const SampleDetails timing = timingSampleDetails(map, object.TimeMs);
            NoteSound sound{};
            sound.Volume = static_cast<uint8_t>(std::clamp(own.Volume > 0 ? own.Volume : timing.Volume, 0, 100));
            sound.SampleIndex = static_cast<uint8_t>(std::clamp(own.Index > 0 ? own.Index : timing.Index, 0, 255));

            if(object.Type != osu::HitType::Slider) return sound;

            sound.BodyAdditions = additionBits(object.HitSound);

            for(size_t edge = 1; edge < object.EdgeSounds.size(); ++edge) sound.EdgeAdditions |= additionBits(object.EdgeSounds[edge]);

            return sound;
        }

        uint8_t soundByte(const HitSoundInfo& info)
        {
            const int normalClass = std::clamp(info.NormalSet, 1, 3) - 1;
            const int additionClass = std::clamp(info.AdditionSet, 1, 3) - 1;
            return static_cast<uint8_t>((info.Additions >> 1) | (normalClass << NORMAL_SET_SHIFT) | (additionClass << ADDITION_SET_SHIFT));
        }

        int pickControlPoint(int slot, int pointCount)
        {
            if(pointCount <= config::N_BEZIER_PTS) return std::min(slot, pointCount - 1);

            return static_cast<int>(std::lround(static_cast<double>(slot) * (pointCount - 1) / (config::N_BEZIER_PTS - 1)));
        }

        int16_t clampShort(double value)
        {
            return static_cast<int16_t>(std::clamp(std::lround(value), -32768L, 32767L));
        }

        uint8_t tailSets(const osu::HitObject& object)
        {
            if(object.EdgeSets.empty()) return 0;

            int normalSet = 0;
            int additionSet = 0;
            parseSampleSets(object.EdgeSets.back(), normalSet, additionSet);
            return static_cast<uint8_t>((normalSet & 3) | ((additionSet & 3) << 2));
        }

        SliderGeometry sliderGeometry(const osu::Beatmap& map, const osu::HitObject& object)
        {
            SliderGeometry geometry{};
            const int pointCount = static_cast<int>(object.ControlPoints.size());

            for(int slot = 0; slot < config::N_BEZIER_PTS; ++slot)
            {
                const osu::ControlPoint& point = object.ControlPoints[pickControlPoint(slot, pointCount)];
                geometry.Ctrl[2 * slot] = clampShort(point.X - object.X);
                geometry.Ctrl[2 * slot + 1] = clampShort(point.Y - object.Y);
            }

            const double velocity = map.SliderVelocityAt(object.TimeMs);
            const double pixelsPerBeat = map.SliderMultiplier * 100.0 * velocity;
            const double beats = pixelsPerBeat > 0.0 ? object.Length / pixelsPerBeat : 0.0;
            const float span = static_cast<float>(std::clamp(beats / config::SLIDER_BEATS_MAX, 0.0, 1.0));
            geometry.SpanQ = static_cast<uint16_t>(std::lround(span * SPAN_QUANT));
            geometry.VelocityQ = static_cast<uint16_t>(std::lround(velocity * VELOCITY_QUANT));
            geometry.Slides = static_cast<uint8_t>(std::clamp(object.Slides, 0, 255));
            geometry.Curve = static_cast<uint8_t>(object.Curve);
            geometry.TailAdditions = static_cast<uint8_t>(object.EdgeSounds.empty() ? 0 : (object.EdgeSounds.back() & OSU_ADDITION_BITS) >> 1);
            geometry.TailSets = tailSets(object);
            return geometry;
        }

        SliderGeometry spinnerGeometry(const osu::HitObject& object)
        {
            SliderGeometry geometry{};
            const double span = std::max(0, object.EndTimeMs - object.TimeMs) / SPINNER_SPAN_MS;
            geometry.SpanQ = static_cast<uint16_t>(std::min(std::lround(span), 65535L));
            return geometry;
        }

        uint8_t typeBit(osu::HitType type)
        {
            if(type == osu::HitType::Slider) return TYPE_SLIDER_BIT;
            if(type == osu::HitType::Spinner) return TYPE_SPINNER_BIT;

            return TYPE_CIRCLE_BIT;
        }

        SliderPath sliderPath(const osu::HitObject& object)
        {
            SliderPath path{};

            if(object.Type != osu::HitType::Slider) return path;

            const int available = static_cast<int>(object.ControlPoints.size());
            const int count = std::min(available, config::PATH_POINTS);

            for(int k = 0; k < count; ++k)
            {
                const osu::ControlPoint& point = object.ControlPoints[k + 1 == count ? available - 1 : k];
                path.Points[2 * k] = clampShort(point.X - object.X);
                path.Points[2 * k + 1] = clampShort(point.Y - object.Y);
            }

            path.Length = static_cast<float>(object.Length);
            path.Count = static_cast<uint8_t>(count);
            path.Curve = static_cast<uint8_t>(object.Curve);
            path.Slides = static_cast<uint8_t>(std::clamp(object.Slides, 0, 255));
            return path;
        }

        void assignGeometry(EncodedDiff& diff, NoteEvent& event, const SliderGeometry& geometry, const SliderPath& path)
        {
            if(event.GeometrySlot != NO_GEOMETRY)
            {
                diff.Geometry[event.GeometrySlot] = geometry;
                diff.Paths[event.GeometrySlot] = path;
                return;
            }

            event.GeometrySlot = static_cast<uint16_t>(diff.Geometry.size());
            diff.Geometry.push_back(geometry);
            diff.Paths.push_back(path);
        }

        void mergeObject(const osu::Beatmap& map, size_t index, int generalSet, NoteEvent& event, EncodedDiff& diff)
        {
            const osu::HitObject& object = map.HitObjects[index];
            const bool afterSpinner = index > 0 && map.HitObjects[index - 1].Type == osu::HitType::Spinner;
            const bool newCombo = object.NewCombo || index == 0 || afterSpinner || object.Type == osu::HitType::Spinner;
            event.TypeMask |= typeBit(object.Type);
            event.X = clampShort(object.X);
            event.Y = clampShort(object.Y);
            event.Flags = static_cast<uint8_t>((newCombo ? FLAG_NEW_COMBO : 0) | ((object.ComboSkip & 7) << COMBO_SKIP_SHIFT) | FLAG_HAS_HITSOUND);
            event.Sound = soundByte(resolveHitSound(map, object, generalSet));
            diff.Sounds.back() = noteSound(map, object);

            if(object.Type == osu::HitType::Slider && !object.ControlPoints.empty()) assignGeometry(diff, event, sliderGeometry(map, object), sliderPath(object));
            else if(object.Type == osu::HitType::Spinner && event.GeometrySlot == NO_GEOMETRY) assignGeometry(diff, event, spinnerGeometry(object), SliderPath{});
        }

        void encodeEvents(const osu::Beatmap& map, int frameCount, EncodedDiff& diff)
        {
            const int generalSet = generalSampleSet(map.SampleSet);

            for(size_t index = 0; index < map.HitObjects.size(); ++index)
            {
                const int frame = MsToFrame(map.HitObjects[index].TimeMs);

                if(frame < 0 || frame >= frameCount) continue;

                if(diff.Events.empty() || diff.Events.back().Frame != static_cast<uint32_t>(frame))
                {
                    NoteEvent event{};
                    event.Frame = static_cast<uint32_t>(frame);
                    event.GeometrySlot = NO_GEOMETRY;
                    diff.Events.push_back(event);
                    diff.Sounds.push_back({});
                }

                mergeObject(map, index, generalSet, diff.Events.back(), diff);
            }
        }

        std::vector<kernels::HostNote> decodeNotes(const EncodedDiff& diff)
        {
            std::vector<kernels::HostNote> notes;
            notes.reserve(diff.Events.size());

            for(const NoteEvent& event : diff.Events) notes.push_back(kernels::DecodeNoteHost(event, event.GeometrySlot == NO_GEOMETRY ? nullptr : &diff.Geometry[event.GeometrySlot]));

            return notes;
        }

        std::vector<int> referenceMovements(const std::vector<kernels::HostNote>& notes)
        {
            std::vector<int> reference(notes.size(), -1);
            int current = -1;

            for(size_t j = 0; j < notes.size(); ++j)
            {
                if(notes[j].Type == NOTE_SPINNER) current = -1;
                else if(j > 0 && std::hypot(notes[j].HeadX - notes[j - 1].ExitX, notes[j].HeadY - notes[j - 1].ExitY) >= config::STACK_PX) current = static_cast<int>(j);

                reference[j] = current;
            }

            return reference;
        }

        void linkContext(EncodedDiff& diff)
        {
            const std::vector<kernels::HostNote> notes = decodeNotes(diff);
            const std::vector<int> reference = referenceMovements(notes);
            int previous = -1;

            for(int i = 0; i < static_cast<int>(notes.size()); ++i)
            {
                while(previous + 1 < i && notes[previous + 1].Frame <= notes[i].Frame - config::CONTEXT_LAG) ++previous;

                const bool hasPrevious = previous >= 0 && notes[previous].Frame <= notes[i].Frame - config::CONTEXT_LAG;
                diff.Events[i].PrevBack = hasPrevious ? static_cast<uint8_t>(i - previous) : 0;
                const int movement = hasPrevious ? reference[previous] : -1;
                diff.Events[i].RefBack = (movement >= 0 && i - movement <= MAX_REF_BACK) ? static_cast<uint16_t>(i - movement) : 0;
            }
        }

        std::vector<bool> visitedTimingPoints(const osu::Beatmap& map, int frameCount)
        {
            const int count = static_cast<int>(map.TimingPoints.size());
            std::vector<bool> visited(map.TimingPoints.size(), false);
            int active = 0;

            if(count == 0) return visited;

            for(int frame = 0; frame < frameCount; ++frame)
            {
                const double timeMs = kernels::FrameTimeMsHost(frame);

                while(active + 1 < count && map.TimingPoints[active + 1].OffsetMs <= timeMs) ++active;

                visited[active] = true;
            }

            return visited;
        }

        void encodeTiming(const osu::Beatmap& map, int frameCount, EncodedDiff& diff)
        {
            const std::vector<bool> visited = visitedTimingPoints(map, frameCount);
            int state = -1;

            for(size_t i = 0; i < map.TimingPoints.size(); ++i)
            {
                const osu::TimingPoint& point = map.TimingPoints[i];

                if(visited[i] && point.Uninherited) state = static_cast<int>(i);

                TimingRecord record{};
                record.OffsetMs = point.OffsetMs;
                record.BeatLength = point.BeatLength;
                record.Meter = static_cast<uint8_t>(std::clamp(point.Meter, 0, 255));
                record.Flags = static_cast<uint8_t>((point.Uninherited ? TIMING_UNINHERITED : 0) | (point.Kiai() ? TIMING_KIAI : 0));
                record.SampleSet = static_cast<uint8_t>(std::clamp(point.SampleSet, 0, 255));
                record.Volume = static_cast<uint8_t>(std::clamp(point.Volume, 0, 255));
                record.StateIndex = state;
                diff.Timing.push_back(record);
            }
        }

        double medianBpmRow(const EncodedDiff& diff, const std::vector<kernels::HostNote>& notes)
        {
            constexpr int MAX_SAMPLES = 16;
            const int count = static_cast<int>(notes.size());
            const int samples = std::min(MAX_SAMPLES, count);
            std::vector<double> rows;

            for(int k = 0; k < samples; ++k)
            {
                float conditioning[config::N_COND];
                const int frame = notes[static_cast<size_t>(k) * (count - 1) / std::max(1, samples - 1)].Frame;
                kernels::ConditioningRowsHost(diff.Timing.data(), static_cast<int>(diff.Timing.size()), diff.Record, frame, conditioning);
                rows.push_back(conditioning[6]);
            }

            std::nth_element(rows.begin(), rows.begin() + static_cast<long>(rows.size() / 2), rows.end());
            return rows[rows.size() / 2];
        }

        void summarize(EncodedDiff& diff)
        {
            const std::vector<kernels::HostNote> notes = decodeNotes(diff);

            if(notes.size() < 2) return;

            const double beatMs = 60000.0 / (std::max(medianBpmRow(diff, notes), 0.1) * 250.0);
            double beats = 0.0;
            int gaps = 0;

            for(size_t i = 1; i < notes.size(); ++i)
            {
                const double gap = (notes[i].Frame - notes[i - 1].Frame) * config::FRAME_DT_MS / beatMs;

                if(gap <= 0.0 || gap > 4.0) continue;

                beats += gap;
                ++gaps;
            }

            const MapStyle style = ComputeStyle(notes, beatMs);
            diff.Record.Density = beats > 0.0 ? static_cast<float>(gaps / beats) : 0.0f;
            diff.Record.Bpm = static_cast<float>(60000.0 / beatMs);
            std::ranges::copy(style, diff.Record.Style);
        }

        void fillScalars(const osu::Beatmap& map, int frameCount, EncodedDiff& diff)
        {
            diff.Record.FrameCount = static_cast<uint32_t>(frameCount);
            diff.Record.CircleSize = map.CircleSize;
            diff.Record.ApproachRate = map.ApproachRate;
            diff.Record.OverallDifficulty = map.OverallDifficulty;
            diff.Record.HpDrainRate = map.HpDrainRate;
            diff.Record.SliderMultiplier = map.SliderMultiplier;
            diff.Record.SliderTickRate = map.SliderTickRate;
            diff.Record.GeneralSampleSet = static_cast<uint32_t>(generalSampleSet(map.SampleSet));
            diff.Record.BeatmapId = static_cast<uint32_t>(std::max(map.BeatmapId, 0));
            diff.Creator = map.Creator;
            diff.Version = map.Version;
        }
    }

    int MsToFrame(double timeMs)
    {
        return static_cast<int>(std::round(timeMs * 0.001 * config::SAMPLE_RATE / config::HOP_SIZE));
    }

    EncodedDiff EncodeDiff(const osu::Beatmap& map, int frameCount)
    {
        EncodedDiff diff;
        fillScalars(map, frameCount, diff);
        encodeEvents(map, frameCount, diff);
        linkContext(diff);
        encodeTiming(map, frameCount, diff);
        summarize(diff);
        diff.Info = QuantizeInfo(DescribeMap(map, diff.Record), {});
        return diff;
    }
}
