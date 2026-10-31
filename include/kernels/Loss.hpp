#pragma once

#include <kernels/Batch.hpp>

#include <cuda_runtime.h>

namespace osubilstm::kernels
{
    enum class LossMode
    {
        Rhythm,
        Full
    };

    enum LossTerm
    {
        LOSS_TOTAL,
        LOSS_BCE,
        LOSS_TYPE,
        LOSS_DIST,
        LOSS_ANGLE,
        LOSS_SDIR,
        LOSS_SLEN,
        LOSS_SHAPE,
        LOSS_SDUR,
        LOSS_SHAPE_CLASS,
        LOSS_NEW_COMBO,
        LOSS_ADDITIONS,
        LOSS_NORMAL_SET,
        LOSS_ADDITION_SET,
        LOSS_BEAT,
        LOSS_DOWNBEAT,
        LOSS_KIAI,
        LOSS_TEMPO,
        LOSS_DENSITY,
        LOSS_VOLUME,
        LOSS_SAMPLE_INDEX,
        LOSS_SLIDER_SOUNDS,
        LOSS_KNOBS,
        LOSS_TAGS,
        LOSS_REPEATS,
        LOSS_SV,
        LOSS_PATH_SHAPE,
        LOSS_TERMS
    };

    struct LossView
    {
        LossMode Mode = LossMode::Rhythm;
        int Batch = 0;
        int Window = 0;
        int OutputRows = 1;
        float PositiveWeight = 1.0f;
        float GradientScale = 1.0f;
        const float* Logits = nullptr;
        const float* Bias = nullptr;
        const FrameTarget* Targets = nullptr;
        const WindowState* States = nullptr;
        const float* LossScale = nullptr;
        Precision GradientPrecision = Precision::Float32;
        void* LogitGradients = nullptr;
        float* BiasGradient = nullptr;
        float* WindowLosses = nullptr;
    };

    void LaunchLoss(const LossView& view, cudaStream_t stream);
}
