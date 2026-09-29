#include <gpu/Check.hpp>
#include <kernels/Metrics.hpp>

#include <cstddef>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int METRIC_THREADS = 256;
        constexpr int ONSET_TOLERANCE = config::PEAK_RADIUS;
        constexpr int BEAT_TOLERANCE = 1;
        constexpr float BEAT_THRESHOLD = 0.5f;
        constexpr float KIAI_THRESHOLD = 0.5f;

        struct BlockCounts
        {
            unsigned int OnsetPredicted[config::N_ONSET_THRESHOLDS];
            unsigned int OnsetMatchedPredictions[config::N_ONSET_THRESHOLDS];
            unsigned int OnsetMatchedNotes[config::N_ONSET_THRESHOLDS];
            unsigned int OnsetNotes;
            unsigned int BeatPredicted;
            unsigned int BeatMatchedPredictions;
            unsigned int BeatMatchedBeats;
            unsigned int Beats;
            unsigned int TempoCorrect;
            unsigned int TempoFrames;
            unsigned int KiaiCorrect;
            unsigned int KiaiFrames;
        };

        constexpr int BLOCK_COUNT_FIELDS = sizeof(BlockCounts) / sizeof(unsigned int);
        static_assert(sizeof(MetricTotals) - offsetof(MetricTotals, OnsetPredicted) == sizeof(BlockCounts));

        __device__ float sigmoid(float value)
        {
            return 1.0f / (1.0f + expf(-value));
        }

        __device__ float logitAt(const MetricsView& view, int window, int frame, int row)
        {
            return view.Logits[(static_cast<size_t>(frame) * view.Batch + window) * view.OutputRows + row] + view.Bias[row];
        }

        __device__ bool localMaximum(const float* probabilities, int actual, int frame)
        {
            const float value = probabilities[frame];

            for(int k = 1; k <= config::PEAK_RADIUS; ++k)
            {
                if(frame - k >= 0 && probabilities[frame - k] > value) return false;
                if(frame + k < actual && probabilities[frame + k] >= value) return false;
            }

            return true;
        }

        __device__ float strongestPeakNear(const float* probabilities, int actual, int frame, int tolerance)
        {
            float strongest = -1.0f;

            for(int u = max(0, frame - tolerance); u <= min(actual - 1, frame + tolerance); ++u)
            {
                if(localMaximum(probabilities, actual, u)) strongest = fmaxf(strongest, probabilities[u]);
            }

            return strongest;
        }

        __device__ bool flagNear(const FrameTarget* targets, int actual, int frame, int tolerance, bool beats)
        {
            for(int u = max(0, frame - tolerance); u <= min(actual - 1, frame + tolerance); ++u)
            {
                if(beats ? (targets[u].FrameFlags & FRAME_BEAT) != 0 : (targets[u].Flags & TARGET_NOTE) != 0) return true;
            }

            return false;
        }

        __device__ void onsetCounts(const float* onset, const FrameTarget* targets, int actual, int frame, BlockCounts& counts)
        {
            const float probability = onset[frame];
            const bool peak = localMaximum(onset, actual, frame);
            const bool noteNear = peak && flagNear(targets, actual, frame, ONSET_TOLERANCE, false);
            const bool note = (targets[frame].Flags & TARGET_NOTE) != 0;
            const float strongest = note ? strongestPeakNear(onset, actual, frame, ONSET_TOLERANCE) : -1.0f;

            for(int k = 0; k < config::N_ONSET_THRESHOLDS; ++k)
            {
                const bool predicted = peak && probability >= config::ONSET_THRESHOLDS[k];

                if(predicted) atomicAdd(&counts.OnsetPredicted[k], 1u);
                if(predicted && noteNear) atomicAdd(&counts.OnsetMatchedPredictions[k], 1u);
                if(strongest >= config::ONSET_THRESHOLDS[k]) atomicAdd(&counts.OnsetMatchedNotes[k], 1u);
            }

            if(note) atomicAdd(&counts.OnsetNotes, 1u);
        }

        __device__ void beatCounts(const float* beat, const FrameTarget* targets, int actual, int frame, BlockCounts& counts)
        {
            const FrameTarget& target = targets[frame];

            if(!(target.FrameFlags & FRAME_TIMED)) return;

            const bool predicted = beat[frame] >= BEAT_THRESHOLD && localMaximum(beat, actual, frame);
            const bool isBeat = (target.FrameFlags & FRAME_BEAT) != 0;

            if(predicted) atomicAdd(&counts.BeatPredicted, 1u);
            if(predicted && flagNear(targets, actual, frame, BEAT_TOLERANCE, true)) atomicAdd(&counts.BeatMatchedPredictions, 1u);
            if(isBeat) atomicAdd(&counts.Beats, 1u);
            if(isBeat && strongestPeakNear(beat, actual, frame, BEAT_TOLERANCE) >= BEAT_THRESHOLD) atomicAdd(&counts.BeatMatchedBeats, 1u);
        }

        __device__ void tempoAndKiaiCounts(const MetricsView& view, int window, int frame, const FrameTarget& target, BlockCounts& counts)
        {
            if(!(target.FrameFlags & FRAME_VALID)) return;

            const bool kiai = sigmoid(logitAt(view, window, frame, config::OUT_KIAI)) >= KIAI_THRESHOLD;
            atomicAdd(&counts.KiaiFrames, 1u);

            if(kiai == ((target.FrameFlags & FRAME_KIAI) != 0)) atomicAdd(&counts.KiaiCorrect, 1u);
            if(!(target.FrameFlags & FRAME_TIMED)) return;

            int best = 0;
            float bestLogit = logitAt(view, window, frame, config::OUT_TEMPO);

            for(int k = 1; k < config::N_TEMPO_CLASSES; ++k)
            {
                const float logit = logitAt(view, window, frame, config::OUT_TEMPO + k);

                if(logit <= bestLogit) continue;

                best = k;
                bestLogit = logit;
            }

            atomicAdd(&counts.TempoFrames, 1u);

            if(best == target.TempoClass) atomicAdd(&counts.TempoCorrect, 1u);
        }

        __global__ void accumulateLosses(const float* windowLosses, int batch, MetricTotals* totals)
        {
            const int term = threadIdx.x;

            if(term >= LOSS_TERMS) return;

            float sum = 0.0f;
            unsigned int windows = 0;

            for(int b = 0; b < batch; ++b)
            {
                const float value = windowLosses[b * LOSS_TERMS + term];

                if(term != LOSS_TOTAL && value <= 0.0f) continue;

                sum += value;
                ++windows;
            }

            totals->LossSums[term] += sum;
            totals->LossWindows[term] += windows;
        }

        __global__ void frameMetrics(MetricsView view)
        {
            extern __shared__ float probabilities[];
            __shared__ BlockCounts counts;
            const int window = blockIdx.x;
            const WindowState state = view.States[window];
            const FrameTarget* targets = view.Targets + static_cast<size_t>(window) * view.Window;
            const bool music = view.OutputRows >= config::OUT_STAGE_B_SIZE && (state.Flags & WINDOW_TIMING_HIDDEN);
            float* onset = probabilities;
            float* beat = probabilities + view.Window;

            for(int k = threadIdx.x; k < BLOCK_COUNT_FIELDS; k += blockDim.x) reinterpret_cast<unsigned int*>(&counts)[k] = 0u;

            for(int frame = threadIdx.x; frame < state.Actual; frame += blockDim.x)
            {
                onset[frame] = sigmoid(logitAt(view, window, frame, config::OUT_NOTE));
                beat[frame] = music ? sigmoid(logitAt(view, window, frame, config::OUT_BEAT)) : 0.0f;
            }

            __syncthreads();

            for(int frame = threadIdx.x; frame < state.Actual; frame += blockDim.x)
            {
                if(!(state.Flags & (WINDOW_DRAFT | WINDOW_TIMING_HIDDEN))) onsetCounts(onset, targets, state.Actual, frame, counts);
                if(!music) continue;

                beatCounts(beat, targets, state.Actual, frame, counts);
                tempoAndKiaiCounts(view, window, frame, targets[frame], counts);
            }

            __syncthreads();
            auto* global = reinterpret_cast<unsigned int*>(view.Totals->OnsetPredicted);

            for(int k = threadIdx.x; k < BLOCK_COUNT_FIELDS; k += blockDim.x) atomicAdd(global + k, reinterpret_cast<const unsigned int*>(&counts)[k]);
        }

        __global__ void increment(int* counter)
        {
            ++*counter;
        }
    }

    void LaunchAccumulateLosses(const float* windowLosses, int batch, MetricTotals* totals, cudaStream_t stream)
    {
        accumulateLosses<<<1, 32, 0, stream>>>(windowLosses, batch, totals);
        gpu::ThrowIfLaunchFailed("accumulateLosses");
    }

    void LaunchFrameMetrics(const MetricsView& view, cudaStream_t stream)
    {
        frameMetrics<<<view.Batch, METRIC_THREADS, 2 * static_cast<size_t>(view.Window) * sizeof(float), stream>>>(view);
        gpu::ThrowIfLaunchFailed("frameMetrics");
    }

    void LaunchIncrement(int* counter, cudaStream_t stream)
    {
        increment<<<1, 1, 0, stream>>>(counter);
        gpu::ThrowIfLaunchFailed("increment");
    }
}
