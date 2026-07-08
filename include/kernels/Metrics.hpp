#pragma once

#include <kernels/Batch.hpp>
#include <kernels/Loss.hpp>

#include <cuda_runtime.h>

namespace osubilstm::kernels
{
    struct MetricTotals
    {
        float LossSums[LOSS_TERMS];
        unsigned int LossWindows[LOSS_TERMS];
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

    struct MetricsView
    {
        int Batch = 0;
        int Window = 0;
        int OutputRows = 1;
        const float* Logits = nullptr;
        const float* Bias = nullptr;
        const FrameTarget* Targets = nullptr;
        const WindowState* States = nullptr;
        MetricTotals* Totals = nullptr;
    };

    void LaunchAccumulateLosses(const float* windowLosses, int batch, MetricTotals* totals, cudaStream_t stream);
    void LaunchFrameMetrics(const MetricsView& view, cudaStream_t stream);
    void LaunchIncrement(int* counter, cudaStream_t stream);
}
