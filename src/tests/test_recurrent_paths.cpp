#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <model/BiLstmModel.hpp>
#include <model/LegacyWeights.hpp>
#include <tests/TestSupport.hpp>

#include <cuda_fp16.h>

#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <random>

namespace
{
    using namespace osubilstm;
    constexpr int BATCH = 64;
    constexpr int WINDOW = 128;
    constexpr int TIMED_LAUNCHES = 10;

    struct RunResult
    {
        std::vector<float> Logits;
        std::vector<float> Outputs;
        std::vector<float> Gradients;
        double Milliseconds = 0.0;
    };

    struct Inputs
    {
        std::vector<float> Values;
        std::vector<kernels::FrameTarget> Targets;
    };

    Inputs makeInputs(const model::ModelShape& shape)
    {
        std::mt19937 random(11);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::bernoulli_distribution note(0.05);
        Inputs inputs;
        inputs.Values.assign(static_cast<size_t>(BATCH) * WINDOW * shape.InputStride, 0.0f);

        for(size_t i = 0; i < inputs.Values.size(); ++i) inputs.Values[i] = static_cast<int>(i % shape.InputStride) < shape.InputRows ? normal(random) : 0.0f;

        inputs.Targets.assign(static_cast<size_t>(BATCH) * WINDOW, kernels::FrameTarget{});

        for(kernels::FrameTarget& target : inputs.Targets) target.Flags = note(random) ? kernels::TARGET_NOTE : 0;

        return inputs;
    }

    RunResult run(model::RecurrentKernel kernel, kernels::Precision precision, const std::vector<float>& parameters, const Inputs& inputs, const gpu::BlasLt& blas)
    {
        model::ModelOptions options;
        options.Precision = precision;
        options.Kernel = kernel;
        options.Batch = BATCH;
        options.Window = WINDOW;
        options.Dropout = 0.0f;
        model::BiLstmModel bilstm(options, blas);
        bilstm.SetParameters(parameters);
        gpu::Stream stream;
        const size_t count = inputs.Values.size();
        gpu::DeviceBuffer<unsigned char> deviceInputs(count * (precision == kernels::Precision::Float16 ? 2 : 4));

        if(precision == kernels::Precision::Float16)
        {
            std::vector<__half> halves(count);

            for(size_t i = 0; i < count; ++i) halves[i] = __float2half_rn(inputs.Values[i]);

            gpu::ThrowIfFailed(cudaMemcpy(deviceInputs.Data(), halves.data(), deviceInputs.Bytes(), cudaMemcpyHostToDevice), "inputs");
        }
        else
        {
            gpu::ThrowIfFailed(cudaMemcpy(deviceInputs.Data(), inputs.Values.data(), deviceInputs.Bytes(), cudaMemcpyHostToDevice), "inputs");
        }

        gpu::DeviceBuffer<kernels::FrameTarget> targets(inputs.Targets.size());
        gpu::DeviceBuffer<kernels::WindowState> states(BATCH);
        gpu::ThrowIfFailed(cudaMemcpy(targets.Data(), inputs.Targets.data(), targets.Bytes(), cudaMemcpyHostToDevice), "targets");
        gpu::ThrowIfFailed(cudaMemset(states.Data(), 0, states.Bytes()), "states");
        gpu::Graph graph;
        graph.Capture(stream.Get(), [&]
                      {
            bilstm.RecordForward(deviceInputs.Data(), false, stream.Get());
            bilstm.RecordLoss(targets.Data(), states.Data(), 20.0f, stream.Get());
            bilstm.RecordBackward(false, stream.Get()); });
        graph.Launch(stream.Get());
        stream.Synchronize();
        const gpu::Event start(true);
        const gpu::Event stop(true);
        start.Record(stream.Get());

        for(int launch = 0; launch < TIMED_LAUNCHES; ++launch) graph.Launch(stream.Get());

        stop.Record(stream.Get());
        stop.Synchronize();
        return {bilstm.Logits(), bilstm.LayerOutput(1), bilstm.Gradients(), stop.MillisecondsSince(start) / TIMED_LAUNCHES};
    }

    double maxDifference(const std::vector<float>& left, const std::vector<float>& right)
    {
        double worst = 0.0;

        for(size_t i = 0; i < left.size(); ++i) worst = std::max(worst, static_cast<double>(std::abs(left[i] - right[i])));

        return worst;
    }

    double relativeL2(const std::vector<float>& value, const std::vector<float>& reference)
    {
        double difference = 0.0;
        double norm = 0.0;

        for(size_t i = 0; i < value.size(); ++i)
        {
            difference += (value[i] - reference[i]) * (value[i] - reference[i]);
            norm += reference[i] * reference[i];
        }

        return std::sqrt(difference / norm);
    }
}

int main()
{
    tests::Checker checker;
    const model::ModelShape shape;
    const model::ParameterLayout layout(shape);
    const std::vector<float> parameters = model::ImportLegacy(model::InitialRhythmModel(shape, 7), layout);
    const Inputs inputs = makeInputs(shape);
    gpu::BlasLt blas(32u << 20);
    const RunResult reference = run(model::RecurrentKernel::Stepwise, kernels::Precision::Float32, parameters, inputs, blas);
    const RunResult stepwise = run(model::RecurrentKernel::Stepwise, kernels::Precision::Float16, parameters, inputs, blas);
    const RunResult persistent = run(model::RecurrentKernel::Persistent, kernels::Precision::Float16, parameters, inputs, blas);

    std::cout << std::format("fp16 stepwise vs fp32: hidden max {:.2e}, logits max {:.2e}, gradients rel L2 {:.2e}\n", maxDifference(stepwise.Outputs, reference.Outputs), maxDifference(stepwise.Logits, reference.Logits), relativeL2(stepwise.Gradients, reference.Gradients));
    std::cout << std::format("fp16 persistent vs fp32: hidden max {:.2e}, logits max {:.2e}, gradients rel L2 {:.2e}\n", maxDifference(persistent.Outputs, reference.Outputs), maxDifference(persistent.Logits, reference.Logits), relativeL2(persistent.Gradients, reference.Gradients));
    std::cout << std::format("persistent vs stepwise fp16: hidden max {:.2e}\n", maxDifference(persistent.Outputs, stepwise.Outputs));
    std::cout << std::format("graph time (forward + loss + backward, T={} B={}): fp32 stepwise {:.2f} ms, fp16 stepwise {:.2f} ms, fp16 persistent {:.2f} ms\n", WINDOW, BATCH, reference.Milliseconds, stepwise.Milliseconds, persistent.Milliseconds);
    checker.Expect(maxDifference(persistent.Outputs, reference.Outputs) <= 2e-2, "persistent fp16 hidden states within 2e-2 of fp32");
    checker.Expect(maxDifference(persistent.Outputs, stepwise.Outputs) <= 1e-2, "persistent and stepwise fp16 agree");
    checker.Expect(relativeL2(persistent.Gradients, reference.Gradients) <= 2e-2, "persistent fp16 gradients within 2e-2 relative L2");
    checker.Expect(relativeL2(stepwise.Gradients, reference.Gradients) <= 2e-2, "stepwise fp16 gradients within 2e-2 relative L2");
    return checker.Finish("recurrent paths");
}
