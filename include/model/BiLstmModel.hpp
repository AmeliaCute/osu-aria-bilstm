#pragma once

#include <gpu/Arena.hpp>
#include <gpu/BlasLt.hpp>
#include <gpu/DeviceBuffer.hpp>
#include <kernels/Loss.hpp>
#include <kernels/Lstm.hpp>
#include <kernels/Optimizer.hpp>
#include <model/ParameterLayout.hpp>

#include <cuda_runtime.h>

#include <vector>

namespace osubilstm::model
{
    enum class RecurrentKernel
    {
        Persistent,
        Stepwise
    };

    struct ModelOptions
    {
        ModelShape Shape;
        kernels::Precision Precision = kernels::Precision::Float16;
        RecurrentKernel Kernel = RecurrentKernel::Persistent;
        kernels::LossMode Loss = kernels::LossMode::Rhythm;
        float Dropout = config::DROPOUT_RATE;
        ClipMode Clip = ClipMode::PerDirection;
        bool DecayWeights = false;
        int Batch = config::BATCH_SIZE;
        int Window = config::WINDOW_SIZE;
        uint64_t Seed = 7;
        kernels::OptimizerSettings Optimizer;
    };

    struct Activations
    {
        std::vector<void*> Gates;
        std::vector<float*> Cells;
        std::vector<void*> Outputs;
        std::vector<void*> Dropped;
        float* Logits = nullptr;
        void* LogitGradients = nullptr;
        float* HiddenGradients[2] = {nullptr, nullptr};
        void* Ones = nullptr;
        float* RecurrentGradient = nullptr;
        float* CellGradient = nullptr;
        float* Partials = nullptr;
        int* Counters = nullptr;
        float* WindowLosses = nullptr;
    };

    struct DeviceScalars
    {
        int Step;
        int AdamStep;
        int GoodSteps;
        int NonFinite;
        float LossScale;
        float LearningRate;
    };

    class BiLstmModel
    {
        public:
        BiLstmModel(const ModelOptions& options, const gpu::BlasLt& blas);

        void SetParameters(const std::vector<float>& parameters);
        std::vector<float> Parameters() const;
        std::vector<float> Gradients() const;
        DeviceScalars Scalars() const;
        void ResetOptimizer();
        std::vector<float> FirstMoment() const;
        std::vector<float> SecondMoment() const;
        void RestoreOptimizer(const std::vector<float>& first, const std::vector<float>& second, const DeviceScalars& values);

        void RecordForward(const void* inputs, bool training, cudaStream_t stream);
        void RecordLoss(const kernels::FrameTarget* targets, const kernels::WindowState* states, float positiveWeight, cudaStream_t stream);
        void RecordBackward(bool training, cudaStream_t stream);
        void RecordOptimizer(cudaStream_t stream);

        std::vector<float> Logits() const;
        std::vector<float> LayerOutput(int layer) const;
        std::vector<float> WindowLosses() const;

        int* StepCounter() const { return &scalars.Data()->Step; }

        const float* DeviceLogits() const { return activations.Logits; }

        const float* DeviceHeadBias() const { return master.Data() + layout.HeadBias(); }

        const float* DeviceWindowLosses() const { return activations.WindowLosses; }

        const ParameterLayout& Layout() const { return layout; }

        const ModelOptions& Options() const { return options; }

        size_t ActivationBytes() const { return arena.Capacity(); }

        private:
        ModelOptions options;
        ParameterLayout layout;
        const gpu::BlasLt& blas;
        gpu::DeviceBuffer<float> master;
        gpu::DeviceBuffer<unsigned char> working;
        gpu::DeviceBuffer<float> gradients;
        gpu::DeviceBuffer<float> firstMoment;
        gpu::DeviceBuffer<float> secondMoment;
        gpu::DeviceBuffer<kernels::ParameterChunk> chunks;
        gpu::DeviceBuffer<float> groupNorms;
        gpu::DeviceBuffer<DeviceScalars> scalars;
        gpu::Arena arena;
        Activations activations;
        std::vector<const void*> layerInputs;
        int chunkCount = 0;

        struct Plans
        {
            std::vector<gpu::Matmul> InputProjection;
            std::vector<gpu::Matmul> RecurrentWeightGradient;
            std::vector<gpu::Matmul> InputWeightGradient;
            std::vector<gpu::Matmul> BiasGradient;
            std::vector<gpu::Matmul> InputGradient;
            gpu::Matmul RecurrentStep;
            gpu::Matmul RecurrentBackStep;
            gpu::Matmul Head;
            gpu::Matmul HeadWeightGradient;
            gpu::Matmul HeadInputGradient;
        } plans;

        template <typename Allocator>
        Activations layoutActivations(Allocator& allocator) const;

        size_t elementBytes() const;
        const void* weights() const;
        const void* weightAt(size_t offset) const;
        cudaDataType_t dataType() const;
        cublasComputeType_t computeType() const;
        void createPlans();
        void fillOnes();
        kernels::RecurrentView recurrentView(int layer, bool training) const;
        void recordStepwiseForward(int layer, const kernels::RecurrentView& view, cudaStream_t stream);
        void recordStepwiseBackward(int layer, const kernels::RecurrentView& view, cudaStream_t stream);
        void recordLayerGradients(int layer, cudaStream_t stream);
        kernels::OptimizerState optimizerState() const;
        std::vector<float> downloadActivation(const void* source, size_t count) const;
    };
}
