#pragma once

#include <kernels/Batch.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace osubilstm::kernels
{
    inline constexpr uint16_t NO_CLIP_GROUP = 0xFFFF;
    inline constexpr int OPTIMIZER_CHUNK = 8192;

    struct ParameterChunk
    {
        uint64_t Offset;
        uint32_t Count;
        uint16_t ClipGroup;
        uint16_t Decay;
    };

    struct OptimizerSettings
    {
        float PeakLearningRate = static_cast<float>(config::LEARNING_RATE);
        int WarmupSteps = config::WARMUP_STEPS;
        int TotalSteps = 1;
        float MinimumRatio = static_cast<float>(config::LR_MIN_RATIO);
        float Beta1 = static_cast<float>(config::ADAM_BETA1);
        float Beta2 = static_cast<float>(config::ADAM_BETA2);
        float Epsilon = static_cast<float>(config::ADAM_EPS);
        float WeightDecay = 0.0f;
        float ClipNorm = static_cast<float>(config::GRAD_CLIP);
        int ClipGroups = 1;
        int DynamicLossScale = 0;
        float FixedLearningRate = 0.0f;
    };

    struct OptimizerState
    {
        float* Master = nullptr;
        void* Working = nullptr;
        float* Gradients = nullptr;
        float* FirstMoment = nullptr;
        float* SecondMoment = nullptr;
        const ParameterChunk* Chunks = nullptr;
        int ChunkCount = 0;
        float* GroupNorms = nullptr;
        int* NonFinite = nullptr;
        float* LossScale = nullptr;
        int* GoodSteps = nullptr;
        int* Step = nullptr;
        int* AdamStep = nullptr;
        float* LearningRate = nullptr;
    };

    void LaunchOptimizer(const OptimizerState& state, const OptimizerSettings& settings, cudaStream_t stream);
}
