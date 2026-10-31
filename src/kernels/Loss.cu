#include <gpu/Check.hpp>
#include <kernels/Loss.hpp>

#include <cuda_fp16.h>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int LOSS_THREADS = 256;
        constexpr float EPSILON = 1e-9f;
        constexpr float LOGIT_LIMIT = 20.723265f;
        constexpr int SLIDER_SOUND_ROWS = 2 * config::N_ADDITIONS;

        enum Count
        {
            COUNT_NOTE,
            COUNT_SLIDER,
            COUNT_POSITION,
            COUNT_ANGLE,
            COUNT_SHAPE,
            COUNT_HITSOUND,
            COUNT_ADDITION_SET,
            COUNT_TIMED,
            COUNT_UNTIMED_VALID,
            COUNT_DENSITY,
            COUNT_SLIDER_SOUND,
            COUNT_KNOB,
            COUNT_TAG,
            COUNT_PATH_SHAPE,
            COUNTS
        };

        __constant__ float termWeights[LOSS_TERMS] = {0.0f, 0.0f, static_cast<float>(config::BETA), static_cast<float>(config::GAMMA), static_cast<float>(config::ANGLE_W), static_cast<float>(config::SDIR_W), static_cast<float>(config::SLEN_W), static_cast<float>(config::DELTA), static_cast<float>(config::DELTA), static_cast<float>(config::SHAPECLS_W), static_cast<float>(config::NC_W), static_cast<float>(config::ADD_W), static_cast<float>(config::SSET_W), static_cast<float>(config::SSET_W), static_cast<float>(config::BEAT_W), static_cast<float>(config::DOWNBEAT_W), static_cast<float>(config::KIAI_W), static_cast<float>(config::TEMPO_W), static_cast<float>(config::LOCAL_DENSITY_W), static_cast<float>(config::VOLUME_W), static_cast<float>(config::SAMPLE_INDEX_W), static_cast<float>(config::SLIDER_SOUND_W), static_cast<float>(config::KNOB_W), static_cast<float>(config::TAG_W), static_cast<float>(config::REPEAT_W), static_cast<float>(config::SV_W), static_cast<float>(config::PATH_SHAPE_W)};

        struct Masks
        {
            float Note;
            float Slider;
            float Position;
            float Angle;
            float Shape;
            float Hitsound;
            float AdditionSet;
            float Timed;
            float UntimedValid;
            float Density;
            float SliderSound;
            float Knob;
            float Tag;
            float PathShape;
        };

        struct Totals
        {
            float Counts[COUNTS];
            float Terms[LOSS_TERMS];
            float Bias[config::OUT_FULL_SIZE];
        };

        struct GradientSink
        {
            void* Data;
            Precision Kind;
            float Scale;
            size_t Base;
            float* Bias;

            __device__ void Put(int row, float value) const
            {
                const float scaled = value * Scale;

                if(Kind == Precision::Float16) static_cast<__half*>(Data)[Base + row] = __float2half_rn(scaled);
                else static_cast<float*>(Data)[Base + row] = scaled;

                atomicAdd(Bias + row, scaled);
            }
        };

        __device__ float unit(bool condition)
        {
            return condition ? 1.0f : 0.0f;
        }

        __device__ Masks masksOf(const FrameTarget& target, const WindowState& state)
        {
            const uint32_t windowFlags = state.Flags;
            const bool note = (target.Flags & TARGET_NOTE) != 0;
            const bool hitsound = (target.Flags & TARGET_HITSOUND_MASK) != 0;
            const bool slider = note && (target.TypeMask & pack::TYPE_SLIDER_BIT);
            const bool valid = (target.FrameFlags & FRAME_VALID) != 0;
            const bool timingHidden = (windowFlags & WINDOW_TIMING_HIDDEN) != 0;
            Masks masks;
            masks.Note = unit(note);
            masks.Slider = unit(slider);
            masks.Position = unit(target.Flags & TARGET_POSITION_MASK);
            masks.Angle = unit(target.Flags & TARGET_ANGLE_MASK);
            masks.Shape = unit(target.Flags & TARGET_SHAPE_MASK);
            masks.Hitsound = unit(hitsound);
            masks.AdditionSet = unit(hitsound && (target.Sound & pack::ADDITIONS_MASK));
            masks.Timed = unit(timingHidden && (target.FrameFlags & FRAME_TIMED));
            masks.UntimedValid = unit(timingHidden && valid);
            masks.Density = unit(valid && !(windowFlags & WINDOW_DRAFT));
            masks.SliderSound = unit(hitsound && (target.Flags & TARGET_PRIMARY_SLIDER));
            masks.Knob = unit(valid && state.HiddenDescriptors != 0u && !(windowFlags & WINDOW_DRAFT));
            masks.Tag = unit(valid && (state.TagState & TAGS_KNOWN) && (state.TagState & TAGS_HIDDEN) && !(windowFlags & WINDOW_DRAFT));
            masks.PathShape = unit((target.Flags & TARGET_SHAPE_MASK) && target.PathShape != NO_PATH_SHAPE);
            return masks;
        }

        __device__ float onsetLabel(const FrameTarget* targets, int frame, int window)
        {
            if(targets[frame].Flags & TARGET_NOTE) return 1.0f;

            const bool near = (frame > 0 && (targets[frame - 1].Flags & TARGET_NOTE)) || (frame + 1 < window && (targets[frame + 1].Flags & TARGET_NOTE));
            return near ? static_cast<float>(config::TARGET_WIDEN) : 0.0f;
        }

        __device__ float softplus(float value)
        {
            return fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
        }

        __device__ float noteTerm(float logit, float label, float positiveWeight, float weight, float frames, const GradientSink& sink)
        {
            const float smooth = static_cast<float>(config::LABEL_SMOOTH);
            const float clamped = fminf(fmaxf(logit, -LOGIT_LIMIT), LOGIT_LIMIT);
            const float probability = 1.0f / (1.0f + expf(-clamped));
            const float negativeLogP = softplus(-clamped);
            const float negativeLogQ = softplus(clamped);
            const float positive = label * positiveWeight;
            const float negative = 1.0f - label;
            const float loss = positive * ((1.0f - smooth) * negativeLogP + smooth * negativeLogQ) + negative * (smooth * negativeLogP + (1.0f - smooth) * negativeLogQ);
            sink.Put(config::OUT_NOTE, weight * (positive * (probability - (1.0f - smooth)) + negative * (probability - smooth)) / frames);
            return loss;
        }

        __device__ float softmaxTerm(const float* logits, const float* bias, int first, int count, uint64_t targets, float mask, float active, float weight, const GradientSink& sink)
        {
            float largest = -3.4e38f;

            for(int k = 0; k < count; ++k) largest = fmaxf(largest, logits[first + k] + bias[first + k]);

            float sum = 0.0f;

            for(int k = 0; k < count; ++k) sum += expf(logits[first + k] + bias[first + k] - largest);

            const float sumTargets = static_cast<float>(__popcll(targets));
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float probability = expf(logits[first + k] + bias[first + k] - largest) / sum;
                const float target = (targets >> k) & 1ull ? 1.0f : 0.0f;
                if(mask > 0.0f && target > 0.0f) loss -= mask * target * logf(fmaxf(probability, EPSILON));
                sink.Put(first + k, active > 0.5f ? weight * (probability * sumTargets - target) * mask / active : 0.0f);
            }

            return active > 0.5f ? loss : 0.0f;
        }

        __device__ float binaryTerm(const float* logits, const float* bias, int first, int count, uint32_t targets, float mask, float denominator, float weight, const GradientSink& sink)
        {
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float logit = fminf(fmaxf(logits[first + k] + bias[first + k], -LOGIT_LIMIT), LOGIT_LIMIT);
                const float probability = 1.0f / (1.0f + expf(-logit));
                const bool positive = (targets >> k) & 1u;

                if(mask > 0.0f) loss += mask * (positive ? softplus(-logit) : softplus(logit));

                sink.Put(first + k, denominator > 0.5f ? weight * mask * (probability - (positive ? 1.0f : 0.0f)) / denominator : 0.0f);
            }

            return denominator > 0.5f ? loss : 0.0f;
        }

        __device__ float weightedBinaryTerm(const float* logits, const float* bias, int row, bool positive, float positiveWeight, float mask, float denominator, float weight, const GradientSink& sink)
        {
            const float logit = fminf(fmaxf(logits[row] + bias[row], -LOGIT_LIMIT), LOGIT_LIMIT);
            const float probability = 1.0f / (1.0f + expf(-logit));
            const float loss = mask * (positive ? positiveWeight * softplus(-logit) : softplus(logit));
            const float gradient = positive ? positiveWeight * (probability - 1.0f) : probability;
            sink.Put(row, denominator > 0.5f ? weight * mask * gradient / denominator : 0.0f);
            return denominator > 0.5f ? loss : 0.0f;
        }

        __device__ float squaredTerm(const float* logits, const float* bias, int first, int count, const float* targets, float mask, float active, float weight, const GradientSink& sink)
        {
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float probability = 1.0f / (1.0f + expf(-(logits[first + k] + bias[first + k])));
                const float difference = probability - targets[k];
                loss += mask * difference * difference;
                sink.Put(first + k, active > 0.5f ? weight * 2.0f * mask * difference / active * probability * (1.0f - probability) : 0.0f);
            }

            return active > 0.5f ? loss : 0.0f;
        }

        __device__ uint64_t oneHot(bool present, int index)
        {
            return present ? 1ull << index : 0ull;
        }

        __device__ float softTargetTerm(const float* logits, const float* bias, int first, int count, const float* shares, float mask, float active, float weight, const GradientSink& sink)
        {
            float largest = -3.4e38f;

            for(int k = 0; k < count; ++k) largest = fmaxf(largest, logits[first + k] + bias[first + k]);

            float sum = 0.0f;

            for(int k = 0; k < count; ++k) sum += expf(logits[first + k] + bias[first + k] - largest);

            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float probability = expf(logits[first + k] + bias[first + k] - largest) / sum;

                if(mask > 0.0f && shares[k] > 0.0f) loss -= mask * shares[k] * logf(fmaxf(probability, EPSILON));

                sink.Put(first + k, active > 0.5f ? weight * mask * (probability - shares[k]) / active : 0.0f);
            }

            return active > 0.5f ? loss : 0.0f;
        }

        __device__ float tempoTerm(const float* logits, const float* bias, const FrameTarget& target, float mask, float active, const GradientSink& sink)
        {
            const int center = target.TempoClass;
            const float neighbourShare = static_cast<float>(config::TEMPO_NEIGHBOUR_SHARE);
            const float sides = (center > 0 ? 1.0f : 0.0f) + (center + 1 < config::N_TEMPO_CLASSES ? 1.0f : 0.0f);
            float shares[config::N_TEMPO_CLASSES];

            for(int k = 0; k < config::N_TEMPO_CLASSES; ++k) shares[k] = k == center ? 1.0f - neighbourShare * sides : (abs(k - center) == 1 ? neighbourShare : 0.0f);

            return softTargetTerm(logits, bias, config::OUT_TEMPO, config::N_TEMPO_CLASSES, shares, mask, active, static_cast<float>(config::TEMPO_W), sink);
        }

        __device__ float knobTerms(const float* logits, const float* bias, const WindowState& state, float mask, float active, bool extended, const GradientSink& sink)
        {
            const bool available = (state.TagState & DESCRIPTORS_AVAILABLE) != 0;
            const int count = extended ? config::N_DESCRIPTORS : config::N_KNOBS;
            float loss = 0.0f;

            for(int knob = 0; knob < count; ++knob)
            {
                const float position = fminf(fmaxf(state.Descriptors[knob], 0.0f), 1.0f) * (config::N_KNOB_BINS - 1);
                const int lower = min(static_cast<int>(position), config::N_KNOB_BINS - 2);
                const float upperShare = position - static_cast<float>(lower);
                const bool trained = (state.HiddenDescriptors & (1u << knob)) && (knob < config::N_LEGACY_KNOBS || available);
                const int first = knob < config::N_KNOBS ? config::OUT_KNOBS + knob * config::N_KNOB_BINS : config::OUT_DESCRIPTORS + (knob - config::N_KNOBS) * config::N_KNOB_BINS;
                float shares[config::N_KNOB_BINS] = {};
                shares[lower] = 1.0f - upperShare;
                shares[lower + 1] = upperShare;
                loss += softTargetTerm(logits, bias, first, config::N_KNOB_BINS, shares, trained ? mask : 0.0f, active, static_cast<float>(config::KNOB_W), sink);
            }

            return loss;
        }

        __device__ float softBinaryTerm(const float* logits, const float* bias, int first, int count, const float* targets, float mask, float denominator, float weight, const GradientSink& sink)
        {
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float logit = fminf(fmaxf(logits[first + k] + bias[first + k], -LOGIT_LIMIT), LOGIT_LIMIT);
                const float probability = 1.0f / (1.0f + expf(-logit));

                if(mask > 0.0f) loss += mask * (targets[k] * softplus(-logit) + (1.0f - targets[k]) * softplus(logit));

                sink.Put(first + k, denominator > 0.5f ? weight * mask * (probability - targets[k]) / denominator : 0.0f);
            }

            return denominator > 0.5f ? loss : 0.0f;
        }

        __device__ void extendedTerms(const float* logits, const float* bias, const FrameTarget& target, const WindowState& state, const Masks& masks, const float* counts, const GradientSink& sink, float* terms)
        {
            const bool slider = (target.Flags & TARGET_PRIMARY_SLIDER) != 0;
            const bool path = masks.PathShape > 0.0f;
            terms[LOSS_TAGS] += softBinaryTerm(logits, bias, config::OUT_TAGS, config::N_TAGS, state.Tags, masks.Tag, counts[COUNT_TAG] * config::N_TAGS, static_cast<float>(config::TAG_W), sink);
            terms[LOSS_REPEATS] += softmaxTerm(logits, bias, config::OUT_REPEATS, config::N_REPEAT_CLASSES, oneHot(slider, target.RepeatClass), masks.Slider, counts[COUNT_SLIDER], static_cast<float>(config::REPEAT_W), sink);
            terms[LOSS_SV] += softmaxTerm(logits, bias, config::OUT_SV, config::N_SV_CLASSES, oneHot(slider, target.SvClass), masks.Slider, counts[COUNT_SLIDER], static_cast<float>(config::SV_W), sink);
            terms[LOSS_PATH_SHAPE] += softmaxTerm(logits, bias, config::OUT_PATH_SHAPE, config::N_PATH_SHAPES, oneHot(path, path ? target.PathShape : 0), masks.PathShape, counts[COUNT_PATH_SHAPE], static_cast<float>(config::PATH_SHAPE_W), sink);
        }

        __device__ void fullTerms(const float* logits, const float* bias, const FrameTarget& target, const Masks& masks, const float* counts, const GradientSink& sink, float* terms)
        {
            const bool note = masks.Note > 0.0f;
            const bool slider = (target.Flags & TARGET_PRIMARY_SLIDER) != 0;
            const bool shape = (target.Flags & TARGET_SHAPE_VALID) != 0;
            const float zeros[config::N_SHAPE] = {};
            const float duration = slider ? target.SliderDuration : 0.0f;
            terms[LOSS_TYPE] += softmaxTerm(logits, bias, config::OUT_TYPE, 3, note ? target.TypeMask : 0u, masks.Note, counts[COUNT_NOTE], static_cast<float>(config::BETA), sink);
            terms[LOSS_DIST] += softmaxTerm(logits, bias, config::OUT_DIST, config::N_DIST_BINS, oneHot(note, target.DistBin), masks.Position, counts[COUNT_POSITION], static_cast<float>(config::GAMMA), sink);
            terms[LOSS_ANGLE] += softmaxTerm(logits, bias, config::OUT_ANGLE, config::N_ANGLE_BINS, oneHot(note && (target.Flags & TARGET_ANGLE_VALID), target.AngleBin), masks.Angle, counts[COUNT_ANGLE], static_cast<float>(config::ANGLE_W), sink);
            terms[LOSS_SDIR] += softmaxTerm(logits, bias, config::OUT_SDIR, config::N_ANGLE_BINS, oneHot(shape, target.SliderDirectionBin), masks.Shape, counts[COUNT_SHAPE], static_cast<float>(config::SDIR_W), sink);
            terms[LOSS_SLEN] += softmaxTerm(logits, bias, config::OUT_SLEN, config::N_DIST_BINS, oneHot(slider, target.SliderLengthBin), masks.Slider, counts[COUNT_SLIDER], static_cast<float>(config::SLEN_W), sink);
            terms[LOSS_SHAPE] += squaredTerm(logits, bias, config::OUT_SHAPE, config::N_SHAPE, shape ? target.Shape : zeros, masks.Shape, counts[COUNT_SHAPE], static_cast<float>(config::DELTA), sink);
            terms[LOSS_SDUR] += squaredTerm(logits, bias, config::OUT_SDUR, 1, &duration, masks.Slider, counts[COUNT_SLIDER], static_cast<float>(config::DELTA), sink);
            terms[LOSS_SHAPE_CLASS] += softmaxTerm(logits, bias, config::OUT_SHAPECLS, config::N_SHAPE_CLASSES, oneHot(shape, target.ShapeClass), masks.Shape, counts[COUNT_SHAPE], static_cast<float>(config::SHAPECLS_W), sink);
            terms[LOSS_NEW_COMBO] += binaryTerm(logits, bias, config::OUT_NC, 1, note && (target.Sound & SOUND_NEW_COMBO) ? 1u : 0u, masks.Hitsound, counts[COUNT_HITSOUND], static_cast<float>(config::NC_W), sink);
            terms[LOSS_ADDITIONS] += binaryTerm(logits, bias, config::OUT_ADD, config::N_ADDITIONS, note ? (target.Sound & pack::ADDITIONS_MASK) : 0u, masks.Hitsound, counts[COUNT_HITSOUND] * config::N_ADDITIONS, static_cast<float>(config::ADD_W), sink);
            terms[LOSS_NORMAL_SET] += softmaxTerm(logits, bias, config::OUT_NSET, config::N_SAMPLE_SETS, oneHot(note, target.NormalSet), masks.Hitsound, counts[COUNT_HITSOUND], static_cast<float>(config::SSET_W), sink);
            terms[LOSS_ADDITION_SET] += softmaxTerm(logits, bias, config::OUT_ASET, config::N_SAMPLE_SETS, oneHot(note, target.AdditionSet), masks.AdditionSet, counts[COUNT_ADDITION_SET], static_cast<float>(config::SSET_W), sink);
        }

        __device__ void musicTerms(const float* logits, const float* bias, const FrameTarget& target, const Masks& masks, const float* counts, const GradientSink& sink, float* terms)
        {
            const bool note = masks.Note > 0.0f;
            const float beatWeight = static_cast<float>(config::BEAT_POS_WEIGHT);
            const float density = fminf(static_cast<float>(target.DensityQ / config::DENSITY_QUANT / config::LOCAL_DENSITY_MAX), 1.0f);
            const uint32_t sliderSounds = target.BodyAdditions | (static_cast<uint32_t>(target.EdgeAdditions) << config::N_ADDITIONS);
            terms[LOSS_BEAT] += weightedBinaryTerm(logits, bias, config::OUT_BEAT, target.FrameFlags & FRAME_BEAT, beatWeight, masks.Timed, counts[COUNT_TIMED], static_cast<float>(config::BEAT_W), sink);
            terms[LOSS_DOWNBEAT] += weightedBinaryTerm(logits, bias, config::OUT_DOWNBEAT, target.FrameFlags & FRAME_DOWNBEAT, beatWeight, masks.Timed, counts[COUNT_TIMED], static_cast<float>(config::DOWNBEAT_W), sink);
            terms[LOSS_KIAI] += weightedBinaryTerm(logits, bias, config::OUT_KIAI, target.FrameFlags & FRAME_KIAI, 1.0f, masks.UntimedValid, counts[COUNT_UNTIMED_VALID], static_cast<float>(config::KIAI_W), sink);
            terms[LOSS_TEMPO] += tempoTerm(logits, bias, target, masks.Timed, counts[COUNT_TIMED], sink);
            terms[LOSS_DENSITY] += squaredTerm(logits, bias, config::OUT_DENSITY, 1, &density, masks.Density, counts[COUNT_DENSITY], static_cast<float>(config::LOCAL_DENSITY_W), sink);
            terms[LOSS_VOLUME] += softmaxTerm(logits, bias, config::OUT_VOLUME, config::N_VOLUME_CLASSES, oneHot(note, target.VolumeClass), masks.Hitsound, counts[COUNT_HITSOUND], static_cast<float>(config::VOLUME_W), sink);
            terms[LOSS_SAMPLE_INDEX] += softmaxTerm(logits, bias, config::OUT_SAMPLE_INDEX, config::N_SAMPLE_INDEX_CLASSES, oneHot(note, target.SampleIndexClass), masks.Hitsound, counts[COUNT_HITSOUND], static_cast<float>(config::SAMPLE_INDEX_W), sink);
            terms[LOSS_SLIDER_SOUNDS] += binaryTerm(logits, bias, config::OUT_BODY_ADD, SLIDER_SOUND_ROWS, sliderSounds, masks.SliderSound, counts[COUNT_SLIDER_SOUND] * SLIDER_SOUND_ROWS, static_cast<float>(config::SLIDER_SOUND_W), sink);
        }

        __device__ void countMasks(const FrameTarget* targets, int window, const WindowState& state, Totals& totals)
        {
            float local[COUNTS] = {};

            for(int frame = threadIdx.x; frame < window; frame += blockDim.x)
            {
                const Masks masks = masksOf(targets[frame], state);
                local[COUNT_NOTE] += masks.Note;
                local[COUNT_SLIDER] += masks.Slider;
                local[COUNT_POSITION] += masks.Position;
                local[COUNT_ANGLE] += masks.Angle;
                local[COUNT_SHAPE] += masks.Shape;
                local[COUNT_HITSOUND] += masks.Hitsound;
                local[COUNT_ADDITION_SET] += masks.AdditionSet;
                local[COUNT_TIMED] += masks.Timed;
                local[COUNT_UNTIMED_VALID] += masks.UntimedValid;
                local[COUNT_DENSITY] += masks.Density;
                local[COUNT_SLIDER_SOUND] += masks.SliderSound;
                local[COUNT_KNOB] += masks.Knob;
                local[COUNT_TAG] += masks.Tag;
                local[COUNT_PATH_SHAPE] += masks.PathShape;
            }

            for(int k = 0; k < COUNTS; ++k) atomicAdd(&totals.Counts[k], local[k]);

            __syncthreads();
        }

        __device__ float termDenominator(int term, const float* counts, int window)
        {
            switch(term)
            {
                case LOSS_BCE: return static_cast<float>(window);
                case LOSS_TYPE: return counts[COUNT_NOTE];
                case LOSS_DIST: return counts[COUNT_POSITION];
                case LOSS_ANGLE: return counts[COUNT_ANGLE];
                case LOSS_SDIR:
                case LOSS_SHAPE:
                case LOSS_SHAPE_CLASS: return counts[COUNT_SHAPE];
                case LOSS_SLEN:
                case LOSS_SDUR: return counts[COUNT_SLIDER];
                case LOSS_NEW_COMBO:
                case LOSS_NORMAL_SET:
                case LOSS_VOLUME:
                case LOSS_SAMPLE_INDEX: return counts[COUNT_HITSOUND];
                case LOSS_ADDITIONS: return counts[COUNT_HITSOUND] * config::N_ADDITIONS;
                case LOSS_ADDITION_SET: return counts[COUNT_ADDITION_SET];
                case LOSS_BEAT:
                case LOSS_DOWNBEAT:
                case LOSS_TEMPO: return counts[COUNT_TIMED];
                case LOSS_KIAI: return counts[COUNT_UNTIMED_VALID];
                case LOSS_DENSITY: return counts[COUNT_DENSITY];
                case LOSS_SLIDER_SOUNDS: return counts[COUNT_SLIDER_SOUND] * SLIDER_SOUND_ROWS;
                case LOSS_KNOBS: return counts[COUNT_KNOB];
                case LOSS_TAGS: return counts[COUNT_TAG] * config::N_TAGS;
                case LOSS_REPEATS:
                case LOSS_SV: return counts[COUNT_SLIDER];
                case LOSS_PATH_SHAPE: return counts[COUNT_PATH_SHAPE];
                default: return 1.0f;
            }
        }

        __device__ void finishWindow(const LossView& view, int window, bool drafted, const Totals& totals)
        {
            for(int row = threadIdx.x; row < view.OutputRows; row += blockDim.x) atomicAdd(view.BiasGradient + row, totals.Bias[row]);

            if(threadIdx.x != 0) return;

            const int lastTerm = view.Mode == LossMode::Rhythm ? LOSS_BCE : (view.OutputRows >= config::OUT_FULL_SIZE ? LOSS_TERMS - 1 : (view.OutputRows >= config::OUT_KNOB_STAGE_SIZE ? LOSS_KNOBS : (view.OutputRows >= config::OUT_STAGE_B_SIZE ? LOSS_SLIDER_SOUNDS : LOSS_ADDITION_SET)));
            float* losses = view.WindowLosses + window * LOSS_TERMS;
            float total = 0.0f;

            for(int term = LOSS_BCE; term < LOSS_TERMS; ++term)
            {
                const float denominator = termDenominator(term, totals.Counts, view.Window);
                float value = term <= lastTerm && denominator > 0.5f ? totals.Terms[term] / denominator : 0.0f;

                if(term == LOSS_BCE) value = drafted ? 0.0f : fmaxf(value, 0.0f);

                const float weight = term == LOSS_BCE ? (view.Mode == LossMode::Full ? static_cast<float>(config::ALPHA) : 1.0f) : termWeights[term];
                losses[term] = value;
                total += weight * value;
            }

            losses[LOSS_TOTAL] = total;
        }

        __global__ void lossKernel(LossView view)
        {
            __shared__ Totals totals;
            const int window = blockIdx.x;

            for(int k = threadIdx.x; k < static_cast<int>(sizeof(Totals) / sizeof(float)); k += blockDim.x) reinterpret_cast<float*>(&totals)[k] = 0.0f;

            __syncthreads();
            const FrameTarget* targets = view.Targets + static_cast<size_t>(window) * view.Window;
            const uint32_t windowFlags = view.States[window].Flags;
            const bool drafted = (windowFlags & WINDOW_DRAFT) != 0;
            const bool full = view.Mode == LossMode::Full;
            const bool music = full && view.OutputRows >= config::OUT_STAGE_B_SIZE;
            const bool knobs = full && view.OutputRows >= config::OUT_KNOB_STAGE_SIZE;
            const bool extended = full && view.OutputRows >= config::OUT_FULL_SIZE;
            const WindowState& state = view.States[window];
            countMasks(targets, view.Window, view.States[window], totals);
            const float scale = view.GradientScale * (view.LossScale ? *view.LossScale : 1.0f);
            const float positiveWeight = view.PositiveWeight / (1.0f + 2.0f * static_cast<float>(config::TARGET_WIDEN));
            const float noteWeight = drafted ? 0.0f : (full ? static_cast<float>(config::ALPHA) : 1.0f);
            float terms[LOSS_TERMS] = {};

            for(int frame = threadIdx.x; frame < view.Window; frame += blockDim.x)
            {
                const size_t base = (static_cast<size_t>(frame) * view.Batch + window) * view.OutputRows;
                const GradientSink sink{view.LogitGradients, view.GradientPrecision, scale, base, totals.Bias};
                const float* logits = view.Logits + base;
                terms[LOSS_BCE] += noteTerm(logits[config::OUT_NOTE] + view.Bias[config::OUT_NOTE], onsetLabel(targets, frame, view.Window), positiveWeight, noteWeight, static_cast<float>(view.Window), sink);

                if(!full) continue;

                const Masks masks = masksOf(targets[frame], state);
                fullTerms(logits, view.Bias, targets[frame], masks, totals.Counts, sink, terms);

                if(music) musicTerms(logits, view.Bias, targets[frame], masks, totals.Counts, sink, terms);
                if(knobs) terms[LOSS_KNOBS] += knobTerms(logits, view.Bias, state, masks.Knob, totals.Counts[COUNT_KNOB], extended, sink);
                if(extended) extendedTerms(logits, view.Bias, targets[frame], state, masks, totals.Counts, sink, terms);
            }

            for(int k = 0; k < LOSS_TERMS; ++k) atomicAdd(&totals.Terms[k], terms[k]);

            __syncthreads();
            finishWindow(view, window, drafted, totals);
        }
    }

    void LaunchLoss(const LossView& view, cudaStream_t stream)
    {
        lossKernel<<<view.Batch, LOSS_THREADS, 0, stream>>>(view);
        gpu::ThrowIfLaunchFailed("lossKernel");
    }
}
