#include <core/Hash.hpp>
#include <gpu/Check.hpp>
#include <kernels/Batch.hpp>
#include <kernels/ConditioningMath.hpp>
#include <kernels/HostMath.hpp>
#include <kernels/NoteMath.hpp>

#include <cuda_fp16.h>

#include <cub/block/block_scan.cuh>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int SETUP_THREADS = 128;
        constexpr int GATHER_THREADS = 256;
        constexpr int SCAN_ITEMS = 8;
        constexpr int MAX_JITTER_WINDOW = GATHER_THREADS * SCAN_ITEMS;
        constexpr int TARGET_THREADS = 128;
        constexpr int EXPAND_THREADS = 256;
        constexpr int COMBO_LOOKBACK = 16;

        __constant__ CurveSignature shapePrototypes[config::N_SHAPE_CLASSES];

        __device__ float uniformAt(uint64_t seed, uint64_t counter)
        {
            return static_cast<float>(SplitMix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) * (1.0f / 16777216.0f);
        }

        __device__ float gaussianAt(uint64_t seed, uint64_t counter)
        {
            const float first = fmaxf(uniformAt(seed, 2 * counter), 1e-7f);
            const float second = uniformAt(seed, 2 * counter + 1);
            return sqrtf(-2.0f * logf(first)) * cospif(2.0f * second);
        }

        __device__ int lowerBoundFrame(const pack::NoteEvent* events, int count, uint32_t frame)
        {
            int low = 0;
            int high = count;

            while(low < high)
            {
                const int middle = (low + high) / 2;

                if(events[middle].Frame < frame) low = middle + 1;
                else high = middle;
            }

            return low;
        }

        __device__ uint32_t windowFlags(const AugmentSettings& augment, uint64_t seed, int actual)
        {
            if(!augment.Enabled) return (augment.ForceDraft ? WINDOW_DRAFT : 0u) | (augment.ForceContext ? WINDOW_CONTEXT : 0u) | (augment.ForceTimingHidden ? WINDOW_TIMING_HIDDEN : 0u) | (augment.ForceKnobsHidden ? WINDOW_KNOBS_HIDDEN : 0u);

            uint32_t flags = 0;

            if(uniformAt(seed, 1) < augment.NoiseProbability) flags |= WINDOW_NOISE;
            if(uniformAt(seed, 2) < augment.MirrorProbability) flags |= WINDOW_FLIP_X;
            if(uniformAt(seed, 3) < augment.MirrorProbability) flags |= WINDOW_FLIP_Y;
            if(actual > 1 && uniformAt(seed, 4) < augment.JitterProbability) flags |= WINDOW_JITTER;
            if(uniformAt(seed, 5) < augment.DraftProbability) flags |= WINDOW_DRAFT | WINDOW_CONTEXT;
            if(uniformAt(seed, 10) < augment.StarHiddenProbability) flags |= WINDOW_STAR_HIDDEN;
            if(!(flags & WINDOW_DRAFT) && uniformAt(seed, 11) < augment.TimingHiddenProbability) flags |= WINDOW_TIMING_HIDDEN;
            if((flags & WINDOW_DRAFT) && uniformAt(seed, 12) < augment.FixProbability) flags |= WINDOW_FIX;

            return flags;
        }

        __device__ void placeFixSpan(const DatasetView& data, const pack::DiffRecord& diff, WindowState& state)
        {
            const TimingState timing = TimingStateAt(data.Timing + diff.FirstTiming, static_cast<int>(diff.TimingCount), FrameTimeMs(static_cast<int>(state.Start)));
            const double barFrames = timing.BeatLength * timing.Meter / config::FRAME_DT_MS;
            const int bars = 1 + min(static_cast<int>(uniformAt(state.Seed, 13) * config::FIX_SPAN_MAX_BARS), config::FIX_SPAN_MAX_BARS - 1);
            const int length = min(static_cast<int>(ceil(bars * barFrames)), state.Actual);
            const int offset = static_cast<int>(uniformAt(state.Seed, 14) * static_cast<float>(state.Actual - length));
            state.KeepGeometry = 1.0f;
            state.SpanStart = state.Start + static_cast<uint32_t>(offset);
            state.SpanEnd = state.SpanStart + static_cast<uint32_t>(length);
        }

        __device__ void drawDraftMask(const AugmentSettings& augment, WindowState& state)
        {
            state.KeepGeometry = uniformAt(state.Seed, 8) < config::EMPTY_DRAFT_PROB ? 0.0f : static_cast<float>(config::RANDOM_KEEP_MIN + config::RANDOM_KEEP_SPAN * uniformAt(state.Seed, 9));
            state.HiddenLevels = 0u;

            if(!augment.Enabled || (state.Flags & (WINDOW_DRAFT | WINDOW_FIX)) != WINDOW_DRAFT) return;
            if(uniformAt(state.Seed, 17) >= augment.MetricMaskProbability) return;

            const int cut = 1 + min(static_cast<int>(uniformAt(state.Seed, 18) * (config::N_METRIC_LEVELS - 1)), config::N_METRIC_LEVELS - 2);
            state.KeepGeometry = static_cast<float>(config::METRIC_KEEP_MIN + (1.0 - config::METRIC_KEEP_MIN) * uniformAt(state.Seed, 19));
            state.HiddenLevels = ALL_METRIC_LEVELS & ~((1u << cut) - 1u);
        }

        __device__ uint32_t hiddenDescriptors(const AugmentSettings& augment, const WindowState& state)
        {
            if(!augment.Enabled) return augment.ForceKnobsHidden ? ALL_DESCRIPTORS : augment.ForceHiddenDescriptors;
            if(state.Flags & WINDOW_DRAFT) return 0u;

            const float draw = uniformAt(state.Seed, 15);

            if(draw < augment.KnobHiddenProbability) return ALL_DESCRIPTORS;
            if(draw >= augment.KnobHiddenProbability + augment.DescriptorSubsetProbability) return 0u;

            uint32_t mask = 0u;

            for(int k = 0; k < config::N_DESCRIPTORS; ++k) mask |= uniformAt(state.Seed, 32 + k) < static_cast<float>(config::DESCRIPTOR_SUBSET_SHARE) ? 1u << k : 0u;

            return mask;
        }

        __device__ void fillDescriptors(const DatasetView& data, const pack::DiffRecord& diff, const AugmentSettings& augment, WindowState& state)
        {
            const pack::DiffInfo* info = data.Infos ? data.Infos + state.Diff : nullptr;
            state.Descriptors[0] = static_cast<float>(ClampUnit(diff.Density / config::DENSITY_MAX));

            for(int k = 0; k < config::N_STYLE; ++k) state.Descriptors[1 + k] = static_cast<float>(ClampUnit(diff.Style[k]));
            for(int k = config::N_LEGACY_KNOBS; k < config::N_DESCRIPTORS; ++k) state.Descriptors[k] = info ? info->Descriptors[k] / 255.0f : 0.0f;
            for(int t = 0; t < config::N_TAGS; ++t) state.Tags[t] = info ? info->Tags[t] / 255.0f : 0.0f;

            state.TagState = (info ? DESCRIPTORS_AVAILABLE : 0u) | (info && info->TagsKnown ? TAGS_KNOWN : 0u);
            const bool hideTags = augment.Enabled ? uniformAt(state.Seed, 16) < augment.TagHiddenProbability : augment.ForceTagsHidden != 0;
            state.TagState |= (state.TagState & TAGS_KNOWN) && hideTags ? TAGS_HIDDEN : 0u;
            state.HiddenDescriptors = hiddenDescriptors(augment, state);
            state.Flags |= state.HiddenDescriptors == ALL_DESCRIPTORS ? WINDOW_KNOBS_HIDDEN : 0u;
        }

        __global__ void setupWindows(DatasetView data, StepSource source, BatchLayout layout, AugmentSettings augment, WindowState* states)
        {
            const int window = blockIdx.x * blockDim.x + threadIdx.x;

            if(window >= layout.Batch) return;

            const int step = source.Step ? *source.Step : 0;
            const long long count = *source.WindowCount > 0 ? *source.WindowCount : 1;
            const WindowRef reference = source.Windows[(static_cast<long long>(step) * layout.Batch + window) % count];
            const pack::DiffRecord& diff = data.Diffs[reference.Diff];
            const pack::SetRecord& set = data.Sets[diff.Set];
            const int remaining = static_cast<int>(set.FrameCount) - static_cast<int>(reference.Start);
            WindowState state{};
            state.Diff = reference.Diff;
            state.Start = reference.Start;
            state.SetFirstFrame = data.StreamedWindow > 0 ? static_cast<uint64_t>(window) * static_cast<uint64_t>(data.StreamedWindow) - reference.Start : set.MfccFirstFrame;
            state.Actual = remaining < layout.Window ? (remaining > 0 ? remaining : 0) : layout.Window;
            state.SongFrames = static_cast<int>(set.FrameCount);
            state.Seed = SplitMix64(augment.Seed ^ (static_cast<uint64_t>(step) << 24) ^ static_cast<uint64_t>(window));
            state.Flags = windowFlags(augment, state.Seed, state.Actual) | (augment.TrainKnownNotes ? WINDOW_TRAIN_KNOWN : 0u);
            state.PhaseShift = (2.0f * uniformAt(state.Seed, 6) - 1.0f) * augment.JitterFrames;
            state.TempoScale = 1.0f + (2.0f * uniformAt(state.Seed, 7) - 1.0f) * augment.TempoJitter;
            drawDraftMask(augment, state);
            const pack::NoteEvent* events = data.Events + diff.FirstEvent;
            const int first = lowerBoundFrame(events, static_cast<int>(diff.EventCount), reference.Start);
            const int last = lowerBoundFrame(events, static_cast<int>(diff.EventCount), reference.Start + static_cast<uint32_t>(state.Actual));
            state.FirstEvent = diff.FirstEvent + static_cast<uint32_t>(first);
            state.EventCount = static_cast<uint32_t>(last - first);

            if(state.Flags & WINDOW_FIX) placeFixSpan(data, diff, state);

            fillDescriptors(data, diff, augment, state);

            states[window] = state;
        }

        struct PhaseTrack
        {
            double Beat[MAX_JITTER_WINDOW];
            double Measure[MAX_JITTER_WINDOW];
            double BeatSlope;
            double MeasureSlope;
        };

        __device__ void wrappedPhases(const DatasetView& data, const WindowState& state, int frame, double& beat, double& measure)
        {
            const pack::DiffRecord& diff = data.Diffs[state.Diff];
            const double timeMs = FrameTimeMs(static_cast<int>(state.Start) + frame);
            const TimingState timing = TimingStateAt(data.Timing + diff.FirstTiming, static_cast<int>(diff.TimingCount), timeMs);
            float rows[4];
            PhaseRows(BeatPhase(timing, timeMs), MeasurePhase(timing, timeMs), rows);
            beat = atan2(static_cast<double>(rows[0]), static_cast<double>(rows[1])) / (2.0 * CUDART_PI);
            measure = atan2(static_cast<double>(rows[2]), static_cast<double>(rows[3])) / (2.0 * CUDART_PI);
        }

        __device__ double nearestTurn(double delta)
        {
            return delta - round(delta);
        }

        __device__ void unwrapPhases(const DatasetView& data, const WindowState& state, PhaseTrack& track)
        {
            using Scan = cub::BlockScan<double, GATHER_THREADS>;
            __shared__ typename Scan::TempStorage storage;
            double beatSteps[SCAN_ITEMS];
            double measureSteps[SCAN_ITEMS];
            double previousBeat = 0.0;
            double previousMeasure = 0.0;
            const int base = threadIdx.x * SCAN_ITEMS;

            if(base > 0 && base < state.Actual) wrappedPhases(data, state, base - 1, previousBeat, previousMeasure);

            for(int i = 0; i < SCAN_ITEMS; ++i)
            {
                const int frame = base + i;
                double beat = previousBeat;
                double measure = previousMeasure;

                if(frame < state.Actual) wrappedPhases(data, state, frame, beat, measure);

                beatSteps[i] = frame == 0 ? beat : (frame < state.Actual ? nearestTurn(beat - previousBeat) : 0.0);
                measureSteps[i] = frame == 0 ? measure : (frame < state.Actual ? nearestTurn(measure - previousMeasure) : 0.0);
                previousBeat = beat;
                previousMeasure = measure;
            }

            Scan(storage).InclusiveSum(beatSteps, beatSteps);
            __syncthreads();
            Scan(storage).InclusiveSum(measureSteps, measureSteps);

            for(int i = 0; i < SCAN_ITEMS; ++i)
            {
                track.Beat[base + i] = beatSteps[i];
                track.Measure[base + i] = measureSteps[i];
            }

            __syncthreads();

            if(threadIdx.x != 0) return;

            track.BeatSlope = (track.Beat[state.Actual - 1] - track.Beat[0]) / (state.Actual - 1);
            track.MeasureSlope = (track.Measure[state.Actual - 1] - track.Measure[0]) / (state.Actual - 1);
        }

        __device__ void jitterRows(const PhaseTrack& track, const WindowState& state, int frame, float* conditioning)
        {
            const double scale = state.TempoScale;
            const double beat = track.Beat[0] + (track.Beat[frame] - track.Beat[0]) * scale + state.PhaseShift * track.BeatSlope;
            const double measure = track.Measure[0] + (track.Measure[frame] - track.Measure[0]) * scale + state.PhaseShift * track.MeasureSlope;
            conditioning[6] = static_cast<float>(ClampUnit(conditioning[6] * scale));
            PhaseRows(beat, measure, conditioning + 8);
        }

        __device__ int metricLevelAt(const DatasetView& data, const pack::DiffRecord& diff, uint32_t frame)
        {
            const double timeMs = FrameTimeMs(static_cast<int>(frame));
            return MetricLevel(TimingStateAt(data.Timing + diff.FirstTiming, static_cast<int>(diff.TimingCount), timeMs), timeMs);
        }

        __device__ bool geometryKnown(const DatasetView& data, const pack::DiffRecord& diff, const WindowState& state, int noteIndex)
        {
            const pack::NoteEvent& event = data.Events[diff.FirstEvent + noteIndex];

            if(event.Flags & pack::FLAG_DRAFT_HIDDEN) return false;
            if(event.Frame >= state.SpanStart && event.Frame < state.SpanEnd) return false;
            if(state.HiddenLevels != 0u && ((state.HiddenLevels >> metricLevelAt(data, diff, event.Frame)) & 1u)) return false;

            return uniformAt(state.Seed ^ 0xA5A5A5A5ull, static_cast<uint64_t>(noteIndex)) < state.KeepGeometry;
        }

        __device__ float jitterPixels(const WindowState& state, int noteIndex, int axis)
        {
            return (2.0f * uniformAt(state.Seed ^ 0x5A5A5A5Aull, static_cast<uint64_t>(noteIndex) * 2 + axis) - 1.0f) * static_cast<float>(config::DRAFT_JITTER_PX);
        }

        __device__ const pack::SliderGeometry* geometryOf(const DatasetView& data, const pack::DiffRecord& diff, const pack::NoteEvent& event)
        {
            return event.GeometrySlot == pack::NO_GEOMETRY ? nullptr : data.Geometry + diff.FirstGeometry + event.GeometrySlot;
        }

        __device__ PlacedNote noteAt(const DatasetView& data, const pack::DiffRecord& diff, const WindowState& state, int index)
        {
            const pack::NoteEvent& event = data.Events[diff.FirstEvent + index];
            return DecodeNote(event, geometryOf(data, diff, event), (state.Flags & WINDOW_FLIP_X) != 0, (state.Flags & WINDOW_FLIP_Y) != 0);
        }

        __device__ float beatsBetween(int fromFrame, int toFrame, double beatMs, double scale)
        {
            return static_cast<float>(ClampUnit((toFrame - fromFrame) * config::FRAME_DT_MS / beatMs / scale));
        }

        __device__ void previousDraftRows(const DatasetView& data, const pack::DiffRecord& diff, const WindowState& state, int previous, float* draft)
        {
            if(previous < 0 || !geometryKnown(data, diff, state, previous)) return;

            const PlacedNote note = noteAt(data, diff, state, previous);
            const pack::NoteEvent& event = data.Events[diff.FirstEvent + previous];
            draft[4] = static_cast<float>((note.ExitX + jitterPixels(state, previous, 0)) / config::OSU_X_MAX);
            draft[5] = static_cast<float>((note.ExitY + jitterPixels(state, previous, 1)) / config::OSU_Y_MAX);
            draft[9] = note.Type == pack::NOTE_SLIDER ? 1.0f : 0.0f;
            draft[12] = 1.0f;
            draft[15] = static_cast<float>(pack::Additions(event.Sound)) / 7.0f;
            int age = 0;

            while(age < COMBO_LOOKBACK && previous - age >= 0 && !(data.Events[diff.FirstEvent + previous - age].Flags & pack::FLAG_NEW_COMBO)) ++age;

            draft[14] = static_cast<float>(age) / COMBO_LOOKBACK;

            if(previous == 0 || !geometryKnown(data, diff, state, previous - 1)) return;

            const PlacedNote before = noteAt(data, diff, state, previous - 1);
            const double dx = note.HeadX - before.ExitX;
            const double dy = note.HeadY - before.ExitY;
            const double distance = hypot(dx, dy);

            if(distance < config::STACK_PX) return;

            draft[6] = static_cast<float>(dx / distance);
            draft[7] = static_cast<float>(dy / distance);
            draft[8] = static_cast<float>(fmin(distance / config::MOVE_DIST_MAX_PX, 1.0));
        }

        __device__ void draftRows(const DatasetView& data, const WindowState& state, int frame, float bpmRow, float* draft)
        {
            for(int k = 0; k < config::N_DRAFT; ++k) draft[k] = 0.0f;

            if(!(state.Flags & WINDOW_DRAFT)) return;

            const pack::DiffRecord& diff = data.Diffs[state.Diff];
            const int count = static_cast<int>(diff.EventCount);
            const int songFrame = static_cast<int>(state.Start) + frame;
            const int at = lowerBoundFrame(data.Events + diff.FirstEvent, count, static_cast<uint32_t>(songFrame));
            const bool isNote = at < count && static_cast<int>(data.Events[diff.FirstEvent + at].Frame) == songFrame;
            const int previous = at - 1;
            const int next = isNote ? at + 1 : at;
            const double beatMs = 60000.0 / (fmax(static_cast<double>(bpmRow), 0.1) * 250.0);
            draft[0] = isNote ? 1.0f : 0.0f;
            draft[1] = previous >= 0 ? beatsBetween(static_cast<int>(data.Events[diff.FirstEvent + previous].Frame), songFrame, beatMs, 4.0) : 1.0f;
            draft[2] = next < count ? beatsBetween(songFrame, static_cast<int>(data.Events[diff.FirstEvent + next].Frame), beatMs, 4.0) : 1.0f;
            draft[3] = next + 1 < count ? beatsBetween(songFrame, static_cast<int>(data.Events[diff.FirstEvent + next + 1].Frame), beatMs, 8.0) : 1.0f;
            previousDraftRows(data, diff, state, previous, draft);

            if(next >= count || !geometryKnown(data, diff, state, next)) return;

            const PlacedNote upcoming = noteAt(data, diff, state, next);
            draft[10] = static_cast<float>((upcoming.HeadX + jitterPixels(state, next, 0)) / config::OSU_X_MAX);
            draft[11] = static_cast<float>((upcoming.HeadY + jitterPixels(state, next, 1)) / config::OSU_Y_MAX);
            draft[13] = 1.0f;
        }

        template <typename Out>
        __device__ void finishColumn(const WindowState& state, const BatchLayout& layout, int frame, float* values, Out* column)
        {
            if(state.Flags & WINDOW_NOISE)
            {
                for(int k = 0; k < config::N_MFCC; ++k) values[k] += config::NOISE_SIGMA * gaussianAt(state.Seed, static_cast<uint64_t>(frame) * config::N_MFCC + k);
            }

            for(int row = 0; row < layout.InputRows; ++row) column[row] = static_cast<Out>(values[row]);
            for(int row = layout.InputRows; row < layout.InputStride; ++row) column[row] = static_cast<Out>(0.0f);
        }

        __device__ void musicRows(const DatasetView& data, const WindowState& state, int songFrame, float* music)
        {
            if(!data.Music) return;

            const pack::MusicFrame frame = data.Music[state.SetFirstFrame + static_cast<uint64_t>(songFrame)];
            music[0] = static_cast<float>(frame.RelativeEnergy) / static_cast<float>(4.0 * pack::RELATIVE_ENERGY_SCALE);
            music[1] = frame.Onset / 255.0f;
            music[2] = frame.LowOnset / 255.0f;
            music[3] = frame.HighOnset / 255.0f;
            music[4] = frame.Brightness / 255.0f;
            music[5] = frame.Novelty / 255.0f;
            music[6] = frame.RepeatLag / 255.0f;
            music[7] = frame.RepeatConfidence / 255.0f;
        }

        __device__ void descriptorRows(const WindowState& state, const BatchLayout& layout, float* values)
        {
            if(layout.InputRows <= config::KNOB_KNOWN_ROW) return;

            const uint32_t hidden = state.HiddenDescriptors;

            if(hidden & 1u) values[config::DENSITY_ROW] = 0.0f;

            for(int k = 0; k < config::N_STYLE; ++k)
            {
                if(hidden & (1u << (1 + k))) values[config::STYLE_ROW + k] = 0.0f;
            }

            values[config::KNOB_KNOWN_ROW] = (hidden & LEGACY_KNOB_MASK) == 0u ? 1.0f : 0.0f;

            if(layout.InputRows <= config::DESCRIPTOR_ROW) return;

            const bool available = (state.TagState & DESCRIPTORS_AVAILABLE) != 0;

            for(int k = 0; k < config::N_DESCRIPTORS; ++k)
            {
                const bool known = !(hidden & (1u << k)) && (k < config::N_LEGACY_KNOBS || available);
                values[config::DESCRIPTOR_KNOWN_ROW + k] = known ? 1.0f : 0.0f;

                if(known && k >= config::N_LEGACY_KNOBS) values[config::DESCRIPTOR_ROW + k - config::N_LEGACY_KNOBS] = state.Descriptors[k];
            }

            const bool tags = (state.TagState & TAGS_KNOWN) && !(state.TagState & TAGS_HIDDEN);
            values[config::TAG_KNOWN_ROW] = tags ? 1.0f : 0.0f;

            for(int t = 0; t < config::N_TAGS && tags; ++t) values[config::TAG_ROW + t] = state.Tags[t];
        }

        __device__ void starRows(const pack::DiffRecord& diff, const WindowState& state, float* star)
        {
            if(diff.StarRating <= 0.0f || (state.Flags & WINDOW_STAR_HIDDEN)) return;

            star[0] = static_cast<float>(ClampUnit(diff.StarRating / config::STAR_SCALE));
            star[1] = 1.0f;
        }

        template <typename Out>
        __device__ void writeColumn(const DatasetView& data, const WindowState& state, const BatchLayout& layout, const PhaseTrack* track, int frame, Out* column)
        {
            float values[config::FULL_INPUT_SIZE] = {};

            if(frame < state.Actual)
            {
                const pack::DiffRecord& diff = data.Diffs[state.Diff];
                const int songFrame = static_cast<int>(state.Start) + frame;
                const int8_t* codes = data.Mfcc + (state.SetFirstFrame + static_cast<uint64_t>(songFrame)) * config::N_MFCC;

                for(int k = 0; k < config::N_MFCC; ++k) values[k] = static_cast<float>(codes[k]) * config::MFCC_DEQUANT_SCALE;

                ConditioningRows(data.Timing + diff.FirstTiming, static_cast<int>(diff.TimingCount), diff, songFrame, values + config::COND_ROW);

                if(track) jitterRows(*track, state, frame, values + config::COND_ROW);

                if(state.Flags & WINDOW_TIMING_HIDDEN)
                {
                    for(int k = config::BPM_ROW; k < config::COND_ROW + config::N_COND; ++k) values[k] = 0.0f;
                }

                values[config::DENSITY_ROW] = static_cast<float>(ClampUnit(diff.Density / config::DENSITY_MAX));
                values[config::PROGRESS_ROW] = static_cast<float>(songFrame) / static_cast<float>(state.SongFrames);

                for(int k = 0; k < config::N_STYLE; ++k) values[config::STYLE_ROW + k] = diff.Style[k];

                if(layout.InputRows <= config::RHYTHM_INPUT_SIZE) return finishColumn(state, layout, frame, values, column);

                musicRows(data, state, songFrame, values + config::MUSIC_ROW);
                descriptorRows(state, layout, values);
                starRows(diff, state, values + config::STAR_ROW);
                draftRows(data, state, frame, values[config::BPM_ROW], values + config::DRAFT_ROW);
            }

            finishColumn(state, layout, frame, values, column);
        }

        template <typename Out>
        __global__ void gatherInputs(DatasetView data, const WindowState* states, BatchLayout layout, Out* inputs)
        {
            __shared__ PhaseTrack track;
            const int window = blockIdx.x;
            const WindowState state = states[window];
            const bool jitter = (state.Flags & (WINDOW_JITTER | WINDOW_TIMING_HIDDEN)) == WINDOW_JITTER && state.Actual > 1 && state.Actual <= MAX_JITTER_WINDOW;

            if(jitter) unwrapPhases(data, state, track);

            __syncthreads();

            for(int frame = threadIdx.x; frame < layout.Window; frame += blockDim.x)
            {
                Out* column = inputs + (static_cast<size_t>(frame) * layout.Batch + window) * layout.InputStride;
                writeColumn(data, state, layout, jitter ? &track : nullptr, frame, column);
            }
        }

        __device__ NoteContextView contextFor(const DatasetView& data, const pack::DiffRecord& diff, const WindowState& state, int index, const pack::NoteEvent& event)
        {
            NoteContextView context{event.PrevBack > 0, 0.0, 0.0, 0.0};

            if(context.HasPrevious)
            {
                const PlacedNote previous = noteAt(data, diff, state, index - event.PrevBack);
                context.ExitX = previous.ExitX;
                context.ExitY = previous.ExitY;
            }

            if(event.RefBack == 0) return context;

            const PlacedNote moved = noteAt(data, diff, state, index - event.RefBack);
            const PlacedNote before = noteAt(data, diff, state, index - event.RefBack - 1);
            context.ReferenceAngle = atan2(moved.HeadY - before.ExitY, moved.HeadX - before.ExitX);
            return context;
        }

        __device__ void encodeSlider(const DatasetView& data, const pack::DiffRecord& diff, const WindowState& state, const NoteContextView& context, const PlacedNote& note, const pack::NoteEvent& event, bool placementTrained, FrameTarget& target)
        {
            const pack::SliderGeometry* geometry = geometryOf(data, diff, event);
            const SliderCode code = EncodeSlider(context, note, geometry, (state.Flags & WINDOW_FLIP_X) != 0, (state.Flags & WINDOW_FLIP_Y) != 0);
            target.Flags |= TARGET_PRIMARY_SLIDER;
            target.SliderLengthBin = static_cast<uint8_t>(code.LengthBin);
            target.SliderDuration = geometry ? static_cast<float>(geometry->SpanQ / pack::SPAN_QUANT) : 0.0f;
            target.RepeatClass = static_cast<uint8_t>(geometry ? min(max(static_cast<int>(geometry->Slides), 1), config::N_REPEAT_CLASSES) - 1 : 0);
            const double velocity = geometry && geometry->VelocityQ > 0 ? geometry->VelocityQ / pack::VELOCITY_QUANT : 1.0;
            target.SvClass = static_cast<uint8_t>(min(max(static_cast<int>(llround((log2(velocity) - config::SV_LOG_MIN) / config::SV_LOG_STEP)), 0), config::N_SV_CLASSES - 1));
            const bool mirrored = ((state.Flags & WINDOW_FLIP_X) != 0) != ((state.Flags & WINDOW_FLIP_Y) != 0);
            const uint8_t shape = data.PathShapes && event.GeometrySlot != pack::NO_GEOMETRY ? data.PathShapes[diff.FirstGeometry + event.GeometrySlot] : NO_PATH_SHAPE;
            target.PathShape = shape != NO_PATH_SHAPE && mirrored && data.MirroredShapes ? data.MirroredShapes[shape] : shape;

            if(!code.ShapeValid) return;

            target.Flags |= TARGET_SHAPE_VALID | (placementTrained ? TARGET_SHAPE_MASK : 0);
            target.SliderDirectionBin = static_cast<uint8_t>(code.DirectionBin);

            for(int k = 0; k < config::N_SHAPE; ++k) target.Shape[k] = code.Shape[k];

            target.ShapeClass = static_cast<uint8_t>(NearestShapeClass(code.Shape, shapePrototypes));
        }

        __device__ void soundTargets(const DatasetView& data, uint32_t eventIndex, FrameTarget& target)
        {
            if(!data.Sounds) return;

            const pack::NoteSound sound = data.Sounds[eventIndex];
            target.VolumeClass = static_cast<uint8_t>(min(static_cast<int>(sound.Volume + 5) / 10, config::N_VOLUME_CLASSES - 1));
            target.SampleIndexClass = static_cast<uint8_t>(min(static_cast<int>(sound.SampleIndex), config::N_SAMPLE_INDEX_CLASSES - 1));
            target.BodyAdditions = sound.BodyAdditions;
            target.EdgeAdditions = sound.EdgeAdditions;
        }

        __device__ bool nearPhaseZero(double phase, double period)
        {
            return fmin(phase, 1.0 - phase) * period < config::FRAME_DT_MS / 2.0;
        }

        __device__ uint8_t tempoClass(double beatLength)
        {
            const double bpm = 60000.0 / beatLength;
            const double position = log2(bpm / config::TEMPO_MIN_BPM) / log2(config::TEMPO_MAX_BPM / config::TEMPO_MIN_BPM);
            return static_cast<uint8_t>(llround(ClampUnit(position) * (config::N_TEMPO_CLASSES - 1)));
        }

        __device__ uint8_t localDensity(const DatasetView& data, const pack::DiffRecord& diff, int songFrame, double beatLength)
        {
            const double half = config::DENSITY_HALF_WINDOW_BEATS * beatLength / config::FRAME_DT_MS;
            const pack::NoteEvent* events = data.Events + diff.FirstEvent;
            const int count = static_cast<int>(diff.EventCount);
            const int first = lowerBoundFrame(events, count, static_cast<uint32_t>(max(0, static_cast<int>(ceil(songFrame - half)))));
            const int last = lowerBoundFrame(events, count, static_cast<uint32_t>(floor(songFrame + half)) + 1u);
            const double density = (last - first) / (2.0 * config::DENSITY_HALF_WINDOW_BEATS);
            return static_cast<uint8_t>(llround(fmin(density * config::DENSITY_QUANT, 255.0)));
        }

        __global__ void frameTargets(DatasetView data, const WindowState* states, BatchLayout layout, FrameTarget* targets)
        {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;

            if(index >= layout.Batch * layout.Window) return;

            const int window = index / layout.Window;
            const int frame = index % layout.Window;
            const WindowState state = states[window];

            if(frame >= state.Actual) return;

            const pack::DiffRecord& diff = data.Diffs[state.Diff];
            const int songFrame = static_cast<int>(state.Start) + frame;
            const double timeMs = FrameTimeMs(songFrame);
            const TimingState timing = TimingStateAt(data.Timing + diff.FirstTiming, static_cast<int>(diff.TimingCount), timeMs);
            FrameTarget& target = targets[index];
            target.DensityQ = localDensity(data, diff, songFrame, timing.BeatLength);
            target.FrameFlags = FRAME_VALID | (timing.Kiai ? FRAME_KIAI : 0);

            if(!timing.Timed) return;

            target.FrameFlags |= FRAME_TIMED;
            target.TempoClass = tempoClass(timing.BeatLength);

            if(nearPhaseZero(BeatPhase(timing, timeMs), timing.BeatLength)) target.FrameFlags |= FRAME_BEAT;
            if(nearPhaseZero(MeasurePhase(timing, timeMs), timing.BeatLength * timing.Meter)) target.FrameFlags |= FRAME_DOWNBEAT;
        }

        __global__ void scatterTargets(DatasetView data, const WindowState* states, BatchLayout layout, FrameTarget* targets)
        {
            const int window = blockIdx.x;
            const WindowState state = states[window];
            const pack::DiffRecord& diff = data.Diffs[state.Diff];
            const bool withContext = (state.Flags & WINDOW_CONTEXT) != 0;
            const bool skipKnown = (state.Flags & (WINDOW_DRAFT | WINDOW_TRAIN_KNOWN)) == WINDOW_DRAFT;

            for(uint32_t k = threadIdx.x; k < state.EventCount; k += blockDim.x)
            {
                const int index = static_cast<int>(state.FirstEvent - diff.FirstEvent + k);
                const pack::NoteEvent& event = data.Events[state.FirstEvent + k];
                const PlacedNote note = noteAt(data, diff, state, index);
                const NoteContextView context = contextFor(data, diff, state, index, event);
                const MovementCode movement = EncodeMovement(context, note.HeadX, note.HeadY, note.Type);
                const bool hidden = !skipKnown || !geometryKnown(data, diff, state, index);
                const bool placementTrained = withContext && hidden;
                FrameTarget target{};
                target.Flags = TARGET_NOTE | (movement.AngleValid ? TARGET_ANGLE_VALID : 0) | (hidden ? TARGET_HITSOUND_MASK : 0);

                if(placementTrained) target.Flags |= (movement.PositionValid ? TARGET_POSITION_MASK : 0) | (movement.AngleValid ? TARGET_ANGLE_MASK : 0);

                target.TypeMask = event.TypeMask;
                target.DistBin = static_cast<uint8_t>(movement.DistBin);
                target.AngleBin = static_cast<uint8_t>(movement.AngleBin);
                target.Sound = static_cast<uint8_t>(pack::Additions(event.Sound) | ((event.Flags & pack::FLAG_NEW_COMBO) ? SOUND_NEW_COMBO : 0) | SOUND_HAS_HITSOUND);
                target.NormalSet = static_cast<uint8_t>(pack::NormalSet(event.Sound));
                target.AdditionSet = static_cast<uint8_t>(pack::AdditionSet(event.Sound));
                soundTargets(data, state.FirstEvent + k, target);

                if(note.Type == pack::NOTE_SLIDER) encodeSlider(data, diff, state, context, note, event, placementTrained, target);

                targets[static_cast<size_t>(window) * layout.Window + (event.Frame - state.Start)] = target;
            }
        }

        __device__ void expandSlider(const FrameTarget& target, float* row)
        {
            if(!(target.Flags & TARGET_PRIMARY_SLIDER)) return;

            row[config::OUT_SLEN + target.SliderLengthBin] = 1.0f;
            row[config::OUT_SDUR] = target.SliderDuration;

            if(!(target.Flags & TARGET_SHAPE_VALID)) return;

            row[config::OUT_SDIR + target.SliderDirectionBin] = 1.0f;

            for(int k = 0; k < config::N_SHAPE; ++k) row[config::OUT_SHAPE + k] = target.Shape[k];

            row[config::OUT_SHAPECLS + target.ShapeClass] = 1.0f;
            row[config::TGT_SHAPE_MASK] = (target.Flags & TARGET_SHAPE_MASK) ? 1.0f : 0.0f;
        }

        __global__ void expandTargets(const FrameTarget* targets, int count, float* dense)
        {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;

            if(index >= count) return;

            const FrameTarget target = targets[index];
            float* row = dense + static_cast<size_t>(index) * config::MODEL_TARGET_SIZE;

            for(int k = 0; k < config::MODEL_TARGET_SIZE; ++k) row[k] = 0.0f;

            if(!(target.Flags & TARGET_NOTE)) return;

            row[config::OUT_NOTE] = 1.0f;

            for(int k = 0; k < 3; ++k) row[config::OUT_TYPE + k] = (target.TypeMask >> k) & 1 ? 1.0f : 0.0f;

            row[config::OUT_DIST + target.DistBin] = 1.0f;

            if(target.Flags & TARGET_ANGLE_VALID) row[config::OUT_ANGLE + target.AngleBin] = 1.0f;

            row[config::TGT_POS_MASK] = (target.Flags & TARGET_POSITION_MASK) ? 1.0f : 0.0f;
            row[config::TGT_ANGLE_MASK] = (target.Flags & TARGET_ANGLE_MASK) ? 1.0f : 0.0f;
            row[config::OUT_NC] = (target.Sound & SOUND_NEW_COMBO) ? 1.0f : 0.0f;

            for(int k = 0; k < config::N_ADDITIONS; ++k) row[config::OUT_ADD + k] = (target.Sound >> k) & 1 ? 1.0f : 0.0f;

            row[config::OUT_NSET + target.NormalSet] = 1.0f;
            row[config::OUT_ASET + target.AdditionSet] = 1.0f;
            row[config::TGT_HS_MASK] = (target.Flags & TARGET_HITSOUND_MASK) ? 1.0f : 0.0f;
            expandSlider(target, row);
        }
    }

    void InitializeShapePrototypes()
    {
        float raw[config::N_SHAPE_CLASSES * 2 * config::SHAPE_SIGNATURE_POINTS];
        ShapePrototypeSignatures(raw);
        gpu::ThrowIfFailed(cudaMemcpyToSymbol(shapePrototypes, raw, sizeof(raw)), "upload shape prototypes");
    }

    void LaunchWindowSetup(const DatasetView& data, const StepSource& source, const BatchLayout& layout, const AugmentSettings& augment, WindowState* states, cudaStream_t stream)
    {
        setupWindows<<<(layout.Batch + SETUP_THREADS - 1) / SETUP_THREADS, SETUP_THREADS, 0, stream>>>(data, source, layout, augment, states);
        gpu::ThrowIfLaunchFailed("setupWindows");
    }

    void LaunchGather(const DatasetView& data, const WindowState* states, const BatchLayout& layout, Precision precision, void* inputs, cudaStream_t stream)
    {
        if(precision == Precision::Float16) gatherInputs<__half><<<layout.Batch, GATHER_THREADS, 0, stream>>>(data, states, layout, static_cast<__half*>(inputs));
        else gatherInputs<float><<<layout.Batch, GATHER_THREADS, 0, stream>>>(data, states, layout, static_cast<float*>(inputs));

        gpu::ThrowIfLaunchFailed("gatherInputs");
    }

    void LaunchTargets(const DatasetView& data, const WindowState* states, const BatchLayout& layout, FrameTarget* targets, cudaStream_t stream)
    {
        gpu::ThrowIfFailed(cudaMemsetAsync(targets, 0, static_cast<size_t>(layout.Batch) * layout.Window * sizeof(FrameTarget), stream), "clear targets");
        scatterTargets<<<layout.Batch, TARGET_THREADS, 0, stream>>>(data, states, layout, targets);
        const int frames = layout.Batch * layout.Window;
        frameTargets<<<(frames + EXPAND_THREADS - 1) / EXPAND_THREADS, EXPAND_THREADS, 0, stream>>>(data, states, layout, targets);
        gpu::ThrowIfLaunchFailed("scatterTargets");
    }

    void LaunchExpandTargets(const FrameTarget* targets, const BatchLayout& layout, float* dense, cudaStream_t stream)
    {
        const int count = layout.Batch * layout.Window;
        expandTargets<<<(count + EXPAND_THREADS - 1) / EXPAND_THREADS, EXPAND_THREADS, 0, stream>>>(targets, count, dense);
        gpu::ThrowIfLaunchFailed("expandTargets");
    }
}
