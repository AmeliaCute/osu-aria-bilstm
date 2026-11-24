#pragma once

#include <core/Config.hpp>
#include <core/PackFormat.hpp>

#include <cuda_runtime.h>

#include <math.h>
#include <math_constants.h>

namespace osubilstm::kernels
{
    struct TimingState
    {
        double BeatLength;
        double OffsetMs;
        int Meter;
        bool Kiai;
        bool Timed;
    };

    __host__ __device__ inline double FrameTimeMs(int frame)
    {
        return static_cast<double>(frame) * config::HOP_SIZE * 1000.0 / config::SAMPLE_RATE;
    }

    __host__ __device__ inline int ActiveTimingIndex(const pack::TimingRecord* records, int count, double timeMs)
    {
        int low = 0;
        int high = count - 1;
        int found = 0;

        while(low <= high)
        {
            const int middle = (low + high) / 2;

            if(records[middle].OffsetMs <= timeMs)
            {
                found = middle;
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return found;
    }

    __host__ __device__ inline TimingState TimingStateAt(const pack::TimingRecord* records, int count, double timeMs)
    {
        TimingState state{500.0, 0.0, 4, false, false};

        if(count <= 0) return state;

        const int active = ActiveTimingIndex(records, count, timeMs);
        const int source = records[active].StateIndex;
        state.Kiai = (records[active].Flags & pack::TIMING_KIAI) != 0;

        if(source < 0) return state;

        state.Timed = true;
        state.BeatLength = fmax(records[source].BeatLength, 1.0);
        state.OffsetMs = records[source].OffsetMs;
        state.Meter = records[source].Meter > 1 ? records[source].Meter : 1;
        return state;
    }

    __host__ __device__ inline double WrappedPhase(double elapsedMs, double periodMs)
    {
        double phase = fmod(elapsedMs / periodMs, 1.0);

        if(phase < 0.0) phase += 1.0;

        return phase;
    }

    __host__ __device__ inline double BeatPhase(const TimingState& state, double timeMs)
    {
        return state.BeatLength > 1.0 ? WrappedPhase(timeMs - state.OffsetMs, state.BeatLength) : 0.0;
    }

    __host__ __device__ inline double MeasurePhase(const TimingState& state, double timeMs)
    {
        return (state.BeatLength > 1.0 && state.Meter > 0) ? WrappedPhase(timeMs - state.OffsetMs, state.BeatLength * state.Meter) : 0.0;
    }

    __host__ __device__ inline int MetricLevel(const TimingState& state, double timeMs)
    {
        if(!state.Timed || state.BeatLength <= 1.0 || state.Meter <= 0) return config::N_METRIC_LEVELS - 1;

        const double beats = WrappedPhase(timeMs - state.OffsetMs, state.BeatLength * state.Meter) * state.Meter;
        const double nearest = round(beats);

        if(fabs(beats - nearest) * state.BeatLength > config::FRAME_DT_MS) return config::N_METRIC_LEVELS - 1;

        const int beat = static_cast<int>(nearest) % state.Meter;

        if(beat == 0) return 0;

        return state.Meter % 2 == 0 && beat == state.Meter / 2 ? 1 : 2;
    }

    __host__ __device__ inline double ClampUnit(double value)
    {
        return fmin(fmax(value, 0.0), 1.0);
    }

    __host__ __device__ inline float BpmRow(const TimingState& state)
    {
        return static_cast<float>(ClampUnit((60000.0 / state.BeatLength) / 250.0));
    }

    __host__ __device__ inline void DifficultyRows(const pack::DiffRecord& diff, float* rows)
    {
        rows[0] = static_cast<float>(ClampUnit(diff.CircleSize / 10.0));
        rows[1] = static_cast<float>(ClampUnit(diff.ApproachRate / 10.0));
        rows[2] = static_cast<float>(ClampUnit(diff.OverallDifficulty / 10.0));
        rows[3] = static_cast<float>(ClampUnit(diff.HpDrainRate / 10.0));
        rows[4] = static_cast<float>(ClampUnit(diff.SliderMultiplier / 3.6));
        rows[5] = static_cast<float>(ClampUnit(diff.SliderTickRate / 2.0));
    }

    __host__ __device__ inline void PhaseRows(double beatPhase, double measurePhase, float* rows)
    {
        rows[0] = static_cast<float>(sin(2.0 * CUDART_PI * beatPhase));
        rows[1] = static_cast<float>(cos(2.0 * CUDART_PI * beatPhase));
        rows[2] = static_cast<float>(sin(2.0 * CUDART_PI * measurePhase));
        rows[3] = static_cast<float>(cos(2.0 * CUDART_PI * measurePhase));
    }

    __host__ __device__ inline void ConditioningRows(const pack::TimingRecord* records, int count, const pack::DiffRecord& diff, int frame, float* rows)
    {
        const double timeMs = FrameTimeMs(frame);
        const TimingState state = TimingStateAt(records, count, timeMs);
        DifficultyRows(diff, rows);
        rows[6] = BpmRow(state);
        rows[7] = state.Kiai ? 1.0f : 0.0f;
        PhaseRows(BeatPhase(state, timeMs), MeasurePhase(state, timeMs), rows + 8);
    }
}
