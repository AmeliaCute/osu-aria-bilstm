#include <gpu/Check.hpp>
#include <kernels/Optimizer.hpp>

#include <cuda_fp16.h>

#include <math_constants.h>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int OPTIMIZER_THREADS = 256;

        __device__ float learningRate(const OptimizerSettings& settings, int step)
        {
            if(settings.FixedLearningRate > 0.0f) return settings.FixedLearningRate;
            if(step < settings.WarmupSteps) return settings.PeakLearningRate * static_cast<float>(step + 1) / static_cast<float>(settings.WarmupSteps);

            const float minimum = settings.PeakLearningRate * settings.MinimumRatio;
            const float progress = fminf(1.0f, static_cast<float>(step - settings.WarmupSteps) / static_cast<float>(max(1, settings.TotalSteps - settings.WarmupSteps)));
            return minimum + (settings.PeakLearningRate - minimum) * 0.5f * (1.0f + cosf(CUDART_PI_F * progress));
        }

        __global__ void gradientNorms(OptimizerState state)
        {
            __shared__ float blockSum[OPTIMIZER_THREADS / 32];
            const ParameterChunk chunk = state.Chunks[blockIdx.x];
            const float* gradients = state.Gradients + chunk.Offset;
            float sum = 0.0f;
            bool finite = true;

            for(uint32_t i = threadIdx.x; i < chunk.Count; i += blockDim.x)
            {
                const float value = gradients[i];
                finite = finite && isfinite(value);
                sum += value * value;
            }

            if(!finite) atomicExch(state.NonFinite, 1);

            for(int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);

            if((threadIdx.x & 31) == 0) blockSum[threadIdx.x >> 5] = sum;

            __syncthreads();

            if(threadIdx.x != 0 || chunk.ClipGroup == NO_CLIP_GROUP) return;

            float total = 0.0f;

            for(int w = 0; w < OPTIMIZER_THREADS / 32; ++w) total += blockSum[w];

            atomicAdd(state.GroupNorms + chunk.ClipGroup, total);
        }

        __global__ void adamUpdate(OptimizerState state, OptimizerSettings settings)
        {
            if(*state.NonFinite) return;

            const ParameterChunk chunk = state.Chunks[blockIdx.x];
            const float inverseScale = 1.0f / *state.LossScale;
            const int adamStep = *state.AdamStep + 1;
            const float rate = learningRate(settings, *state.Step);
            const float firstCorrection = 1.0f - powf(settings.Beta1, static_cast<float>(adamStep));
            const float secondCorrection = 1.0f - powf(settings.Beta2, static_cast<float>(adamStep));
            float clipScale = 1.0f;

            if(chunk.ClipGroup != NO_CLIP_GROUP && settings.ClipNorm > 0.0f)
            {
                const float norm = sqrtf(state.GroupNorms[chunk.ClipGroup]) * inverseScale;
                clipScale = norm > settings.ClipNorm ? settings.ClipNorm / norm : 1.0f;
            }

            const float decay = chunk.Decay ? settings.WeightDecay : 0.0f;

            for(uint32_t i = threadIdx.x; i < chunk.Count; i += blockDim.x)
            {
                const size_t index = chunk.Offset + i;
                const float gradient = state.Gradients[index] * inverseScale * clipScale;
                const float first = settings.Beta1 * state.FirstMoment[index] + (1.0f - settings.Beta1) * gradient;
                const float second = settings.Beta2 * state.SecondMoment[index] + (1.0f - settings.Beta2) * gradient * gradient;
                state.FirstMoment[index] = first;
                state.SecondMoment[index] = second;
                const float weight = state.Master[index] * (1.0f - rate * decay) - rate * (first / firstCorrection) / (sqrtf(second / secondCorrection) + settings.Epsilon);
                state.Master[index] = weight;

                if(state.Working) static_cast<__half*>(state.Working)[index] = __float2half_rn(weight);
            }
        }

        __global__ void finishStep(OptimizerState state, OptimizerSettings settings)
        {
            if(state.LearningRate) *state.LearningRate = learningRate(settings, *state.Step);

            ++*state.Step;

            if(*state.NonFinite)
            {
                if(settings.DynamicLossScale) *state.LossScale = fmaxf(*state.LossScale * 0.5f, 1.0f);

                *state.GoodSteps = 0;
                return;
            }

            ++*state.AdamStep;

            if(!settings.DynamicLossScale || ++*state.GoodSteps < config::LOSS_SCALE_GROWTH_INTERVAL) return;

            *state.LossScale = fminf(*state.LossScale * 2.0f, 65536.0f);
            *state.GoodSteps = 0;
        }
    }

    void LaunchOptimizer(const OptimizerState& state, const OptimizerSettings& settings, cudaStream_t stream)
    {
        gpu::ThrowIfFailed(cudaMemsetAsync(state.GroupNorms, 0, static_cast<size_t>(settings.ClipGroups) * sizeof(float), stream), "clear group norms");
        gpu::ThrowIfFailed(cudaMemsetAsync(state.NonFinite, 0, sizeof(int), stream), "clear non-finite flag");
        gradientNorms<<<state.ChunkCount, OPTIMIZER_THREADS, 0, stream>>>(state);
        adamUpdate<<<state.ChunkCount, OPTIMIZER_THREADS, 0, stream>>>(state, settings);
        finishStep<<<1, 1, 0, stream>>>(state, settings);
        gpu::ThrowIfLaunchFailed("optimizer");
    }
}
