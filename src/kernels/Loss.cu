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

        enum Count
        {
            COUNT_NOTE,
            COUNT_SLIDER,
            COUNT_POSITION,
            COUNT_ANGLE,
            COUNT_SHAPE,
            COUNT_HITSOUND,
            COUNT_ADDITION_SET,
            COUNTS
        };

        struct Masks
        {
            float Note;
            float Slider;
            float Position;
            float Angle;
            float Shape;
            float Hitsound;
            float AdditionSet;
        };

        struct Totals
        {
            float Counts[COUNTS];
            float Terms[LOSS_TERMS];
            float Bias[config::OUT_SIZE];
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

        __device__ Masks masksOf(const FrameTarget& target)
        {
            const bool note = (target.Flags & TARGET_NOTE) != 0;
            const bool hitsound = (target.Flags & TARGET_HITSOUND_MASK) != 0;
            Masks masks;
            masks.Note = note ? 1.0f : 0.0f;
            masks.Slider = note && (target.TypeMask & pack::TYPE_SLIDER_BIT) ? 1.0f : 0.0f;
            masks.Position = (target.Flags & TARGET_POSITION_MASK) ? 1.0f : 0.0f;
            masks.Angle = (target.Flags & TARGET_ANGLE_MASK) ? 1.0f : 0.0f;
            masks.Shape = (target.Flags & TARGET_SHAPE_MASK) ? 1.0f : 0.0f;
            masks.Hitsound = hitsound ? 1.0f : 0.0f;
            masks.AdditionSet = hitsound && (target.Sound & pack::ADDITIONS_MASK) ? 1.0f : 0.0f;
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

        __device__ float softmaxTerm(const float* logits, const float* bias, int first, int count, uint32_t targets, float mask, float active, float weight, const GradientSink& sink)
        {
            float largest = -3.4e38f;

            for(int k = 0; k < count; ++k) largest = fmaxf(largest, logits[first + k] + bias[first + k]);

            float sum = 0.0f;

            for(int k = 0; k < count; ++k) sum += expf(logits[first + k] + bias[first + k] - largest);

            const float sumTargets = static_cast<float>(__popc(targets));
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float probability = expf(logits[first + k] + bias[first + k] - largest) / sum;
                const float target = (targets >> k) & 1u ? 1.0f : 0.0f;
                loss -= mask * target * logf(fmaxf(probability, EPSILON));
                sink.Put(first + k, active > 0.5f ? weight * (probability * sumTargets - target) * mask / active : 0.0f);
            }

            return active > 0.5f ? loss : 0.0f;
        }

        __device__ float binaryTerm(const float* logits, const float* bias, int first, int count, uint32_t targets, float mask, float denominator, float weight, const GradientSink& sink)
        {
            float loss = 0.0f;

            for(int k = 0; k < count; ++k)
            {
                const float probability = fminf(fmaxf(1.0f / (1.0f + expf(-(logits[first + k] + bias[first + k]))), EPSILON), 1.0f - EPSILON);
                const float target = (targets >> k) & 1u ? 1.0f : 0.0f;
                loss -= mask * (target * logf(probability) + (1.0f - target) * logf(1.0f - probability));
                sink.Put(first + k, denominator > 0.5f ? weight * mask * (probability - target) / denominator : 0.0f);
            }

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

        __device__ uint32_t oneHot(bool present, int index)
        {
            return present ? 1u << index : 0u;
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

        __device__ void countMasks(const FrameTarget* targets, int window, Totals& totals)
        {
            float local[COUNTS] = {};

            for(int frame = threadIdx.x; frame < window; frame += blockDim.x)
            {
                const Masks masks = masksOf(targets[frame]);
                local[COUNT_NOTE] += masks.Note;
                local[COUNT_SLIDER] += masks.Slider;
                local[COUNT_POSITION] += masks.Position;
                local[COUNT_ANGLE] += masks.Angle;
                local[COUNT_SHAPE] += masks.Shape;
                local[COUNT_HITSOUND] += masks.Hitsound;
                local[COUNT_ADDITION_SET] += masks.AdditionSet;
            }

            for(int k = 0; k < COUNTS; ++k) atomicAdd(&totals.Counts[k], local[k]);

            __syncthreads();
        }

        __device__ void finishWindow(const LossView& view, int window, bool drafted, Totals& totals)
        {
            const int thread = static_cast<int>(threadIdx.x);

            if(thread >= LOSS_TERMS && thread - LOSS_TERMS >= view.OutputRows) return;

            if(thread >= LOSS_TERMS)
            {
                atomicAdd(view.BiasGradient + thread - LOSS_TERMS, totals.Bias[thread - LOSS_TERMS]);
                return;
            }

            const float* counts = totals.Counts;
            const float denominators[LOSS_TERMS] = {1.0f, static_cast<float>(view.Window), counts[COUNT_NOTE], counts[COUNT_POSITION], counts[COUNT_ANGLE], counts[COUNT_SHAPE], counts[COUNT_SLIDER], counts[COUNT_SHAPE], counts[COUNT_SLIDER], counts[COUNT_SHAPE], counts[COUNT_HITSOUND], counts[COUNT_HITSOUND] * config::N_ADDITIONS, counts[COUNT_HITSOUND], counts[COUNT_ADDITION_SET]};
            const float weights[LOSS_TERMS] = {0.0f, view.Mode == LossMode::Full ? static_cast<float>(config::ALPHA) : 1.0f, static_cast<float>(config::BETA), static_cast<float>(config::GAMMA), static_cast<float>(config::ANGLE_W), static_cast<float>(config::SDIR_W), static_cast<float>(config::SLEN_W), static_cast<float>(config::DELTA), static_cast<float>(config::DELTA), static_cast<float>(config::SHAPECLS_W), static_cast<float>(config::NC_W), static_cast<float>(config::ADD_W), static_cast<float>(config::SSET_W), static_cast<float>(config::SSET_W)};
            const int term = thread;
            float value = term == LOSS_TOTAL ? 0.0f : (denominators[term] > 0.5f ? totals.Terms[term] / denominators[term] : 0.0f);

            if(term == LOSS_BCE) value = drafted ? 0.0f : fmaxf(value, 0.0f);

            view.WindowLosses[window * LOSS_TERMS + term] = value;
            __syncwarp(0x3FFF);

            if(term != LOSS_TOTAL) return;

            float total = 0.0f;

            for(int k = 1; k < LOSS_TERMS; ++k) total += weights[k] * view.WindowLosses[window * LOSS_TERMS + k];

            view.WindowLosses[window * LOSS_TERMS] = total;
        }

        __global__ void lossKernel(LossView view)
        {
            __shared__ Totals totals;
            const int window = blockIdx.x;

            for(int k = threadIdx.x; k < static_cast<int>(sizeof(Totals) / sizeof(float)); k += blockDim.x) reinterpret_cast<float*>(&totals)[k] = 0.0f;

            __syncthreads();
            const FrameTarget* targets = view.Targets + static_cast<size_t>(window) * view.Window;
            const bool drafted = (view.States[window].Flags & WINDOW_DRAFT) != 0;
            countMasks(targets, view.Window, totals);
            const float scale = view.GradientScale * (view.LossScale ? *view.LossScale : 1.0f);
            const float positiveWeight = view.PositiveWeight / (1.0f + 2.0f * static_cast<float>(config::TARGET_WIDEN));
            float terms[LOSS_TERMS] = {};

            for(int frame = threadIdx.x; frame < view.Window; frame += blockDim.x)
            {
                const size_t base = (static_cast<size_t>(frame) * view.Batch + window) * view.OutputRows;
                const GradientSink sink{view.LogitGradients, view.GradientPrecision, scale, base, totals.Bias};
                const float* logits = view.Logits + base;
                const float noteWeight = drafted ? 0.0f : (view.Mode == LossMode::Full ? static_cast<float>(config::ALPHA) : 1.0f);
                terms[LOSS_BCE] += noteTerm(logits[config::OUT_NOTE] + view.Bias[config::OUT_NOTE], onsetLabel(targets, frame, view.Window), positiveWeight, noteWeight, static_cast<float>(view.Window), sink);

                if(view.Mode == LossMode::Full) fullTerms(logits, view.Bias, targets[frame], masksOf(targets[frame]), totals.Counts, sink, terms);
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
