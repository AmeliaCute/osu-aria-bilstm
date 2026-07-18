#include <gpu/Check.hpp>
#include <model/BiLstmModel.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace osubilstm::model
{
    namespace
    {
        constexpr int GATES = 4;
        constexpr int MAX_CLIP_GROUPS = 64;
        constexpr size_t BARRIER_COUNTERS = 2;

        gpu::MatmulShape matmulShape(int rows, int columns, int depth, int64_t leadingA, int64_t leadingB, int64_t leadingC)
        {
            gpu::MatmulShape shape;
            shape.M = rows;
            shape.N = columns;
            shape.K = depth;
            shape.Lda = leadingA;
            shape.Ldb = leadingB;
            shape.Ldc = leadingC;
            return shape;
        }

        template <typename T>
        void download(std::vector<T>& target, const void* source, size_t count)
        {
            target.resize(count);
            gpu::ThrowIfFailed(cudaMemcpy(target.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
        }
    }

    BiLstmModel::BiLstmModel(const ModelOptions& modelOptions, const gpu::BlasLt& blasLt)
        : options(modelOptions), layout(modelOptions.Shape), blas(blasLt), master(layout.Count()), gradients(layout.Count()), firstMoment(layout.Count()), secondMoment(layout.Count()), groupNorms(MAX_CLIP_GROUPS), scalars(1)
    {
        if(options.Kernel == RecurrentKernel::Persistent && (options.Precision != kernels::Precision::Float16 || !kernels::PersistentSupported(options.Shape.Hidden, options.Batch))) throw std::invalid_argument("persistent kernel needs fp16, hidden 256 and a batch multiple of 8 up to 128");

        if(options.Precision == kernels::Precision::Float16) working = gpu::DeviceBuffer<unsigned char>(layout.Count() * sizeof(__half));

        const std::vector<kernels::ParameterChunk> table = layout.Chunks(options.Clip, options.DecayWeights);
        chunks = gpu::DeviceBuffer<kernels::ParameterChunk>(table.size());
        chunkCount = static_cast<int>(table.size());
        gpu::ThrowIfFailed(cudaMemcpy(chunks.Data(), table.data(), chunks.Bytes(), cudaMemcpyHostToDevice), "upload parameter chunks");
        gpu::ArenaSizer sizer;
        layoutActivations(sizer);
        arena = gpu::Arena(sizer.Bytes());
        activations = layoutActivations(arena);
        gpu::ThrowIfFailed(cudaMemset(gradients.Data(), 0, gradients.Bytes()), "clear gradients");
        fillOnes();
        createPlans();
        ResetOptimizer();
    }

    size_t BiLstmModel::elementBytes() const
    {
        return options.Precision == kernels::Precision::Float16 ? sizeof(__half) : sizeof(float);
    }

    cudaDataType_t BiLstmModel::dataType() const
    {
        return options.Precision == kernels::Precision::Float16 ? CUDA_R_16F : CUDA_R_32F;
    }

    cublasComputeType_t BiLstmModel::computeType() const
    {
        return options.Precision == kernels::Precision::Float16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
    }

    const void* BiLstmModel::weights() const
    {
        return options.Precision == kernels::Precision::Float16 ? static_cast<const void*>(working.Data()) : static_cast<const void*>(master.Data());
    }

    const void* BiLstmModel::weightAt(size_t offset) const
    {
        return static_cast<const unsigned char*>(weights()) + offset * elementBytes();
    }

    template <typename Allocator>
    Activations BiLstmModel::layoutActivations(Allocator& allocator) const
    {
        const size_t columns = static_cast<size_t>(options.Batch) * options.Window;
        const size_t hidden = static_cast<size_t>(options.Shape.Hidden);
        const size_t element = elementBytes();
        Activations result;

        for(int layer = 0; layer < options.Shape.Layers; ++layer)
        {
            result.Gates.push_back(allocator.template Take<unsigned char>(columns * 8 * hidden * element));
            result.Cells.push_back(allocator.template Take<float>(columns * 2 * hidden));
            result.Outputs.push_back(allocator.template Take<unsigned char>(columns * 2 * hidden * element));
            result.Dropped.push_back(layer + 1 < options.Shape.Layers ? allocator.template Take<unsigned char>(columns * 2 * hidden * element) : nullptr);
        }

        result.Logits = allocator.template Take<float>(columns * options.Shape.OutputRows);
        result.LogitGradients = allocator.template Take<unsigned char>(columns * options.Shape.OutputRows * element);
        result.HiddenGradients[0] = allocator.template Take<float>(columns * 2 * hidden);
        result.HiddenGradients[1] = allocator.template Take<float>(columns * 2 * hidden);
        result.Ones = allocator.template Take<unsigned char>(columns * element);
        result.RecurrentGradient = allocator.template Take<float>(2 * static_cast<size_t>(options.Batch) * hidden);
        result.CellGradient = allocator.template Take<float>(2 * static_cast<size_t>(options.Batch) * hidden);
        result.Partials = options.Kernel == RecurrentKernel::Persistent ? allocator.template Take<float>(kernels::PersistentPartialCount(options.Batch)) : nullptr;
        result.Counters = allocator.template Take<int>(BARRIER_COUNTERS);
        result.WindowLosses = allocator.template Take<float>(static_cast<size_t>(options.Batch) * kernels::LOSS_TERMS);
        return result;
    }

    void BiLstmModel::fillOnes()
    {
        const size_t columns = static_cast<size_t>(options.Batch) * options.Window;

        if(options.Precision == kernels::Precision::Float16)
        {
            const std::vector<__half> ones(columns, __float2half(1.0f));
            gpu::ThrowIfFailed(cudaMemcpy(activations.Ones, ones.data(), columns * sizeof(__half), cudaMemcpyHostToDevice), "upload ones");
            return;
        }

        const std::vector<float> ones(columns, 1.0f);
        gpu::ThrowIfFailed(cudaMemcpy(activations.Ones, ones.data(), columns * sizeof(float), cudaMemcpyHostToDevice), "upload ones");
    }

    void BiLstmModel::createPlans()
    {
        const int hidden = options.Shape.Hidden;
        const int gates = GATES * hidden;
        const int columns = options.Batch * options.Window;
        const int rows = options.Shape.OutputRows;
        const cudaDataType_t type = dataType();
        const cublasComputeType_t compute = computeType();
        auto make = [&](gpu::MatmulShape shape, cudaDataType_t outputType) {
            shape.TypeA = type;
            shape.TypeB = type;
            shape.TypeC = outputType;
            shape.Compute = compute;
            return gpu::Matmul(blas, shape);
        };

        for(int layer = 0; layer < options.Shape.Layers; ++layer)
        {
            const int input = layout.LayerInput(layer);
            gpu::MatmulShape projection = matmulShape(gates, columns, input, gates, input, 2 * gates);
            projection.BatchCount = 2;
            projection.StrideA = static_cast<int64_t>(layout.DirectionStride(layer));
            projection.StrideC = gates;
            plans.InputProjection.push_back(make(projection, type));

            gpu::MatmulShape recurrentGradient = matmulShape(gates, hidden, columns - options.Batch, 2 * gates, 2 * hidden, gates);
            recurrentGradient.TransB = CUBLAS_OP_T;
            plans.RecurrentWeightGradient.push_back(make(recurrentGradient, CUDA_R_32F));

            gpu::MatmulShape inputGradient = matmulShape(gates, input, columns, 2 * gates, input, gates);
            inputGradient.TransB = CUBLAS_OP_T;
            inputGradient.BatchCount = 2;
            inputGradient.StrideA = gates;
            inputGradient.StrideC = static_cast<int64_t>(layout.DirectionStride(layer));
            plans.InputWeightGradient.push_back(make(inputGradient, CUDA_R_32F));

            gpu::MatmulShape biasGradient = matmulShape(gates, 1, columns, 2 * gates, columns, gates);
            biasGradient.BatchCount = 2;
            biasGradient.StrideA = gates;
            biasGradient.StrideC = static_cast<int64_t>(layout.DirectionStride(layer));
            plans.BiasGradient.push_back(make(biasGradient, CUDA_R_32F));

            gpu::MatmulShape propagated = matmulShape(input, columns, gates, gates, 2 * gates, input);
            propagated.TransA = CUBLAS_OP_T;
            plans.InputGradient.push_back(make(propagated, CUDA_R_32F));
        }

        plans.RecurrentStep = make(matmulShape(gates, options.Batch, hidden, gates, 2 * hidden, 2 * gates), type);
        gpu::MatmulShape backStep = matmulShape(hidden, options.Batch, gates, gates, 2 * gates, hidden);
        backStep.TransA = CUBLAS_OP_T;
        plans.RecurrentBackStep = make(backStep, CUDA_R_32F);
        plans.Head = make(matmulShape(rows, columns, 2 * hidden, rows, 2 * hidden, rows), CUDA_R_32F);
        gpu::MatmulShape headWeights = matmulShape(rows, 2 * hidden, columns, rows, 2 * hidden, rows);
        headWeights.TransB = CUBLAS_OP_T;
        plans.HeadWeightGradient = make(headWeights, CUDA_R_32F);
        gpu::MatmulShape headInput = matmulShape(2 * hidden, columns, rows, rows, rows, 2 * hidden);
        headInput.TransA = CUBLAS_OP_T;
        plans.HeadInputGradient = make(headInput, CUDA_R_32F);
    }

    void BiLstmModel::SetParameters(const std::vector<float>& parameters)
    {
        if(parameters.size() != layout.Count()) throw std::invalid_argument("parameter count differs from the layout");

        gpu::ThrowIfFailed(cudaMemcpy(master.Data(), parameters.data(), master.Bytes(), cudaMemcpyHostToDevice), "upload parameters");

        if(options.Precision != kernels::Precision::Float16) return;

        std::vector<__half> halves(parameters.size());

        for(size_t i = 0; i < parameters.size(); ++i) halves[i] = __float2half_rn(parameters[i]);

        gpu::ThrowIfFailed(cudaMemcpy(working.Data(), halves.data(), working.Bytes(), cudaMemcpyHostToDevice), "upload working parameters");
    }

    std::vector<float> BiLstmModel::Parameters() const
    {
        std::vector<float> parameters;
        download(parameters, master.Data(), layout.Count());
        return parameters;
    }

    std::vector<float> BiLstmModel::Gradients() const
    {
        std::vector<float> values;
        download(values, gradients.Data(), layout.Count());
        const float scale = Scalars().LossScale;

        for(float& value : values) value /= scale;

        return values;
    }

    DeviceScalars BiLstmModel::Scalars() const
    {
        DeviceScalars values{};
        gpu::ThrowIfFailed(cudaMemcpy(&values, scalars.Data(), sizeof(values), cudaMemcpyDeviceToHost), "download scalars");
        return values;
    }

    void BiLstmModel::ResetOptimizer()
    {
        const DeviceScalars initial{0, 0, 0, 0, options.Precision == kernels::Precision::Float16 ? config::INITIAL_LOSS_SCALE : 1.0f, 0.0f};
        gpu::ThrowIfFailed(cudaMemcpy(scalars.Data(), &initial, sizeof(initial), cudaMemcpyHostToDevice), "reset scalars");
        gpu::ThrowIfFailed(cudaMemset(firstMoment.Data(), 0, firstMoment.Bytes()), "clear first moment");
        gpu::ThrowIfFailed(cudaMemset(secondMoment.Data(), 0, secondMoment.Bytes()), "clear second moment");
    }

    std::vector<float> BiLstmModel::FirstMoment() const
    {
        std::vector<float> values;
        download(values, firstMoment.Data(), layout.Count());
        return values;
    }

    std::vector<float> BiLstmModel::SecondMoment() const
    {
        std::vector<float> values;
        download(values, secondMoment.Data(), layout.Count());
        return values;
    }

    void BiLstmModel::RestoreOptimizer(const std::vector<float>& first, const std::vector<float>& second, const DeviceScalars& values)
    {
        if(first.size() != layout.Count() || second.size() != layout.Count()) throw std::invalid_argument("optimizer moments differ from the layout");

        gpu::ThrowIfFailed(cudaMemcpy(firstMoment.Data(), first.data(), firstMoment.Bytes(), cudaMemcpyHostToDevice), "restore first moment");
        gpu::ThrowIfFailed(cudaMemcpy(secondMoment.Data(), second.data(), secondMoment.Bytes(), cudaMemcpyHostToDevice), "restore second moment");
        gpu::ThrowIfFailed(cudaMemcpy(scalars.Data(), &values, sizeof(values), cudaMemcpyHostToDevice), "restore scalars");
    }

    kernels::RecurrentView BiLstmModel::recurrentView(int layer, bool training) const
    {
        kernels::RecurrentView view;
        view.Window = options.Window;
        view.Batch = options.Batch;
        view.HiddenSize = options.Shape.Hidden;
        view.Training = training ? 1 : 0;
        view.DropoutRate = options.Dropout;
        view.DropoutSeed = options.Seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(layer);
        view.Step = StepCounter();
        view.Recurrent[0] = weightAt(layout.Weights(layer, 0));
        view.Recurrent[1] = weightAt(layout.Weights(layer, 1));
        view.Bias[0] = master.Data() + layout.Bias(layer, 0);
        view.Bias[1] = master.Data() + layout.Bias(layer, 1);
        view.Gates = activations.Gates[layer];
        view.Cells = activations.Cells[layer];
        view.Outputs = activations.Outputs[layer];
        view.Dropped = training && options.Dropout > 0.0f ? activations.Dropped[layer] : nullptr;
        view.Counters = activations.Counters;
        view.RecurrentGradient = activations.RecurrentGradient;
        view.CellGradient = activations.CellGradient;
        view.Partials = activations.Partials;
        return view;
    }

    void BiLstmModel::recordStepwiseForward(int layer, const kernels::RecurrentView& view, cudaStream_t stream)
    {
        const size_t element = elementBytes();
        const size_t hidden = static_cast<size_t>(options.Shape.Hidden);
        const size_t columnGates = 8 * hidden * element;
        const size_t columnHidden = 2 * hidden * element;
        auto* gates = static_cast<unsigned char*>(activations.Gates[layer]);
        const auto* outputs = static_cast<const unsigned char*>(activations.Outputs[layer]);

        for(int step = 0; step < options.Window; ++step)
        {
            for(int direction = 0; direction < 2 && step > 0; ++direction)
            {
                const int time = direction == 0 ? step : options.Window - 1 - step;
                const int previous = direction == 0 ? time - 1 : time + 1;
                unsigned char* target = gates + static_cast<size_t>(time) * options.Batch * columnGates + direction * 4 * hidden * element;
                const unsigned char* state = outputs + static_cast<size_t>(previous) * options.Batch * columnHidden + direction * hidden * element;
                plans.RecurrentStep.Run(blas, stream, view.Recurrent[direction], state, target, 1.0f, 1.0f);
            }

            kernels::LaunchCellForward(view, step, options.Precision, stream);
        }
    }

    void BiLstmModel::RecordForward(const void* inputs, bool training, cudaStream_t stream)
    {
        const void* input = inputs;
        layerInputs.clear();

        for(int layer = 0; layer < options.Shape.Layers; ++layer)
        {
            layerInputs.push_back(input);
            plans.InputProjection[layer].Run(blas, stream, weightAt(layout.Weights(layer, 0) + 4 * static_cast<size_t>(options.Shape.Hidden) * options.Shape.Hidden), input, activations.Gates[layer], 1.0f, 0.0f);
            const kernels::RecurrentView view = recurrentView(layer, training && layer + 1 < options.Shape.Layers);

            if(options.Kernel == RecurrentKernel::Persistent) kernels::LaunchPersistentForward(view, stream);
            else recordStepwiseForward(layer, view, stream);

            input = view.Dropped ? view.Dropped : view.Outputs;
        }

        plans.Head.Run(blas, stream, weightAt(layout.HeadWeights()), activations.Outputs.back(), activations.Logits, 1.0f, 0.0f);
    }

    void BiLstmModel::RecordLoss(const kernels::FrameTarget* targets, const kernels::WindowState* states, float positiveWeight, cudaStream_t stream)
    {
        gpu::ThrowIfFailed(cudaMemsetAsync(gradients.Data() + layout.HeadBias(), 0, options.Shape.OutputRows * sizeof(float), stream), "clear head bias gradient");
        kernels::LossView view;
        view.Mode = options.Loss;
        view.Batch = options.Batch;
        view.Window = options.Window;
        view.OutputRows = options.Shape.OutputRows;
        view.PositiveWeight = positiveWeight;
        view.GradientScale = 1.0f / static_cast<float>(options.Batch);
        view.Logits = activations.Logits;
        view.Bias = master.Data() + layout.HeadBias();
        view.Targets = targets;
        view.States = states;
        view.LossScale = &scalars.Data()->LossScale;
        view.GradientPrecision = options.Precision;
        view.LogitGradients = activations.LogitGradients;
        view.BiasGradient = gradients.Data() + layout.HeadBias();
        view.WindowLosses = activations.WindowLosses;
        kernels::LaunchLoss(view, stream);
    }

    void BiLstmModel::recordStepwiseBackward(int layer, const kernels::RecurrentView& view, cudaStream_t stream)
    {
        const size_t element = elementBytes();
        const size_t hidden = static_cast<size_t>(options.Shape.Hidden);
        const size_t columnGates = 8 * hidden * element;
        const auto* gates = static_cast<const unsigned char*>(activations.Gates[layer]);

        for(int step = 0; step < options.Window; ++step)
        {
            kernels::LaunchCellBackward(view, step, options.Precision, stream);

            for(int direction = 0; direction < 2 && step + 1 < options.Window; ++direction)
            {
                const int time = direction == 0 ? options.Window - 1 - step : step;
                const unsigned char* gradient = gates + static_cast<size_t>(time) * options.Batch * columnGates + direction * 4 * hidden * element;
                float* carry = activations.RecurrentGradient + static_cast<size_t>(direction) * options.Batch * hidden;
                plans.RecurrentBackStep.Run(blas, stream, view.Recurrent[direction], gradient, carry, 1.0f, 0.0f);
            }
        }
    }

    void BiLstmModel::recordLayerGradients(int layer, cudaStream_t stream)
    {
        const size_t element = elementBytes();
        const size_t hidden = static_cast<size_t>(options.Shape.Hidden);
        const size_t gates = 4 * hidden;
        const auto* dz = static_cast<const unsigned char*>(activations.Gates[layer]);
        const auto* outputs = static_cast<const unsigned char*>(activations.Outputs[layer]);
        const size_t columnGates = 2 * gates * element;
        const size_t columnHidden = 2 * hidden * element;
        const size_t shift = static_cast<size_t>(options.Batch);
        float* weightGradients = gradients.Data();
        plans.RecurrentWeightGradient[layer].Run(blas, stream, dz + shift * columnGates, outputs, weightGradients + layout.Weights(layer, 0), 1.0f, 0.0f);
        plans.RecurrentWeightGradient[layer].Run(blas, stream, dz + gates * element, outputs + shift * columnHidden + hidden * element, weightGradients + layout.Weights(layer, 1), 1.0f, 0.0f);
        plans.InputWeightGradient[layer].Run(blas, stream, dz, layerInputs[layer], weightGradients + layout.Weights(layer, 0) + gates * hidden, 1.0f, 0.0f);
        plans.BiasGradient[layer].Run(blas, stream, dz, activations.Ones, weightGradients + layout.Bias(layer, 0), 1.0f, 0.0f);

        if(layer == 0) return;

        float* target = activations.HiddenGradients[(options.Shape.Layers - layer) % 2];
        plans.InputGradient[layer].Run(blas, stream, weightAt(layout.Weights(layer, 0) + gates * hidden), dz, target, 1.0f, 0.0f);
        plans.InputGradient[layer].Run(blas, stream, weightAt(layout.Weights(layer, 1) + gates * hidden), dz + gates * element, target, 1.0f, 1.0f);
    }

    void BiLstmModel::RecordBackward(bool training, cudaStream_t stream)
    {
        plans.HeadWeightGradient.Run(blas, stream, activations.LogitGradients, activations.Outputs.back(), gradients.Data() + layout.HeadWeights(), 1.0f, 0.0f);
        plans.HeadInputGradient.Run(blas, stream, weightAt(layout.HeadWeights()), activations.LogitGradients, activations.HiddenGradients[0], 1.0f, 0.0f);

        for(int layer = options.Shape.Layers - 1; layer >= 0; --layer)
        {
            kernels::RecurrentView view = recurrentView(layer, training && layer + 1 < options.Shape.Layers);
            view.SequenceGradient = activations.HiddenGradients[(options.Shape.Layers - 1 - layer) % 2];
            view.MaskSequenceGradient = view.Dropped ? 1 : 0;

            if(options.Kernel == RecurrentKernel::Persistent) kernels::LaunchPersistentBackward(view, stream);
            else recordStepwiseBackward(layer, view, stream);

            recordLayerGradients(layer, stream);
        }
    }

    kernels::OptimizerState BiLstmModel::optimizerState() const
    {
        kernels::OptimizerState state;
        DeviceScalars* device = scalars.Data();
        state.Master = master.Data();
        state.Working = options.Precision == kernels::Precision::Float16 ? working.Data() : nullptr;
        state.Gradients = gradients.Data();
        state.FirstMoment = firstMoment.Data();
        state.SecondMoment = secondMoment.Data();
        state.Chunks = chunks.Data();
        state.ChunkCount = chunkCount;
        state.GroupNorms = groupNorms.Data();
        state.NonFinite = &device->NonFinite;
        state.LossScale = &device->LossScale;
        state.GoodSteps = &device->GoodSteps;
        state.Step = &device->Step;
        state.AdamStep = &device->AdamStep;
        state.LearningRate = &device->LearningRate;
        return state;
    }

    void BiLstmModel::RecordOptimizer(cudaStream_t stream)
    {
        kernels::OptimizerSettings settings = options.Optimizer;
        settings.ClipGroups = layout.ClipGroups(options.Clip);
        settings.DynamicLossScale = options.Precision == kernels::Precision::Float16 ? 1 : 0;
        kernels::LaunchOptimizer(optimizerState(), settings, stream);
    }

    std::vector<float> BiLstmModel::downloadActivation(const void* source, size_t count) const
    {
        std::vector<float> values;

        if(options.Precision == kernels::Precision::Float32)
        {
            download(values, source, count);
            return values;
        }

        std::vector<__half> halves;
        download(halves, source, count);
        values.resize(count);

        for(size_t i = 0; i < count; ++i) values[i] = __half2float(halves[i]);

        return values;
    }

    std::vector<float> BiLstmModel::Logits() const
    {
        std::vector<float> values;
        download(values, activations.Logits, static_cast<size_t>(options.Batch) * options.Window * options.Shape.OutputRows);
        return values;
    }

    std::vector<float> BiLstmModel::LayerOutput(int layer) const
    {
        return downloadActivation(activations.Outputs[layer], static_cast<size_t>(options.Batch) * options.Window * 2 * options.Shape.Hidden);
    }

    std::vector<float> BiLstmModel::WindowLosses() const
    {
        std::vector<float> values;
        download(values, activations.WindowLosses, static_cast<size_t>(options.Batch) * kernels::LOSS_TERMS);
        return values;
    }
}
