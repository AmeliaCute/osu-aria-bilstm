#include <core/Config.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <kernels/Lstm.hpp>
#include <model/BiLstmModel.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>
#include <format>
#include <iostream>
#include <random>

namespace
{
    using namespace osubilstm;
    constexpr int INPUT_ROWS = 5;
    constexpr int INPUT_STRIDE = 8;
    constexpr int HIDDEN = 4;
    constexpr int LAYERS = 2;
    constexpr int BATCH = 2;
    constexpr int WINDOW = 7;
    constexpr double POSITIVE_WEIGHT = 3.0;
    constexpr double STEP = 1e-6;

    struct Problem
    {
        model::ParameterLayout Layout;
        std::vector<double> Inputs;
        std::vector<int> Notes;
    };

    double sigmoid(double value)
    {
        return 1.0 / (1.0 + std::exp(-value));
    }

    std::vector<double> runDirection(const Problem& problem, const std::vector<double>& parameters, int layer, int direction, const std::vector<double>& input, int inputSize)
    {
        const size_t weights = problem.Layout.Weights(layer, direction);
        const size_t bias = problem.Layout.Bias(layer, direction);
        const int rows = 4 * HIDDEN;
        std::vector<double> outputs(static_cast<size_t>(WINDOW) * BATCH * HIDDEN);

        for(int sample = 0; sample < BATCH; ++sample)
        {
            std::vector<double> hidden(HIDDEN, 0.0);
            std::vector<double> cell(HIDDEN, 0.0);

            for(int step = 0; step < WINDOW; ++step)
            {
                const int time = direction == 0 ? step : WINDOW - 1 - step;
                const double* x = input.data() + (static_cast<size_t>(time) * BATCH + sample) * inputSize;
                std::vector<double> next(HIDDEN);

                for(int unit = 0; unit < HIDDEN; ++unit)
                {
                    double z[4];

                    for(int gate = 0; gate < 4; ++gate)
                    {
                        const int row = kernels::PermutedRow(unit, gate);
                        double sum = parameters[bias + row];

                        for(int k = 0; k < HIDDEN; ++k) sum += parameters[weights + static_cast<size_t>(k) * rows + row] * hidden[k];
                        for(int k = 0; k < inputSize; ++k) sum += parameters[weights + static_cast<size_t>(HIDDEN + k) * rows + row] * x[k];

                        z[gate] = sum;
                    }

                    cell[unit] = sigmoid(z[0]) * cell[unit] + sigmoid(z[1]) * std::tanh(z[2]);
                    next[unit] = sigmoid(z[3]) * std::tanh(cell[unit]);
                }

                hidden = next;

                for(int unit = 0; unit < HIDDEN; ++unit) outputs[(static_cast<size_t>(time) * BATCH + sample) * HIDDEN + unit] = hidden[unit];
            }
        }

        return outputs;
    }

    std::vector<double> hostLogits(const Problem& problem, const std::vector<double>& parameters)
    {
        std::vector<double> input = problem.Inputs;
        int inputSize = INPUT_STRIDE;

        for(int layer = 0; layer < LAYERS; ++layer)
        {
            const std::vector<double> forward = runDirection(problem, parameters, layer, 0, input, inputSize);
            const std::vector<double> backward = runDirection(problem, parameters, layer, 1, input, inputSize);
            input.assign(static_cast<size_t>(WINDOW) * BATCH * 2 * HIDDEN, 0.0);

            for(size_t column = 0; column < static_cast<size_t>(WINDOW) * BATCH; ++column)
            {
                for(int unit = 0; unit < HIDDEN; ++unit)
                {
                    input[column * 2 * HIDDEN + unit] = forward[column * HIDDEN + unit];
                    input[column * 2 * HIDDEN + HIDDEN + unit] = backward[column * HIDDEN + unit];
                }
            }

            inputSize = 2 * HIDDEN;
        }

        std::vector<double> logits(static_cast<size_t>(WINDOW) * BATCH);

        for(size_t column = 0; column < logits.size(); ++column)
        {
            double sum = parameters[problem.Layout.HeadBias()];

            for(int k = 0; k < 2 * HIDDEN; ++k) sum += parameters[problem.Layout.HeadWeights() + k] * input[column * 2 * HIDDEN + k];

            logits[column] = sum;
        }

        return logits;
    }

    double hostLoss(const Problem& problem, const std::vector<double>& parameters)
    {
        const std::vector<double> logits = hostLogits(problem, parameters);
        const double smooth = config::LABEL_SMOOTH;
        const double positiveWeight = POSITIVE_WEIGHT / (1.0 + 2.0 * config::TARGET_WIDEN);
        double total = 0.0;

        for(int sample = 0; sample < BATCH; ++sample)
        {
            auto note = [&](int time)
            {
                return time >= 0 && time < WINDOW && problem.Notes[sample * WINDOW + time];
            };

            for(int time = 0; time < WINDOW; ++time)
            {
                const double label = note(time) ? 1.0 : (note(time - 1) || note(time + 1) ? config::TARGET_WIDEN : 0.0);
                const double z = logits[static_cast<size_t>(time) * BATCH + sample];
                const double negativeLogP = std::log1p(std::exp(-z));
                const double negativeLogQ = negativeLogP + z;
                const double positive = label * positiveWeight;
                total += (positive * ((1.0 - smooth) * negativeLogP + smooth * negativeLogQ) + (1.0 - label) * (smooth * negativeLogP + (1.0 - smooth) * negativeLogQ)) / WINDOW;
            }
        }

        return total / BATCH;
    }
}

int main()
{
    tests::Checker checker;
    model::ModelOptions options;
    options.Shape = {INPUT_ROWS, INPUT_STRIDE, HIDDEN, LAYERS, 1};
    options.Precision = kernels::Precision::Float32;
    options.Kernel = model::RecurrentKernel::Stepwise;
    options.Batch = BATCH;
    options.Window = WINDOW;
    options.Dropout = 0.0f;
    Problem problem{model::ParameterLayout(options.Shape), {}, {}};
    std::mt19937 random(3);
    std::uniform_real_distribution<double> uniform(-0.8, 0.8);
    std::vector<float> parameters(problem.Layout.Count(), 0.0f);

    for(float& value : parameters) value = static_cast<float>(uniform(random));

    problem.Inputs.assign(static_cast<size_t>(WINDOW) * BATCH * INPUT_STRIDE, 0.0);

    for(size_t i = 0; i < problem.Inputs.size(); ++i) problem.Inputs[i] = static_cast<int>(i % INPUT_STRIDE) < INPUT_ROWS ? uniform(random) : 0.0;

    problem.Notes = {0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0};
    std::vector<kernels::FrameTarget> targets(static_cast<size_t>(BATCH) * WINDOW, kernels::FrameTarget{});

    for(size_t i = 0; i < targets.size(); ++i) targets[i].Flags = problem.Notes[i] ? kernels::TARGET_NOTE : 0;

    gpu::BlasLt blas(1 << 22);
    gpu::Stream stream;
    model::BiLstmModel bilstm(options, blas);
    bilstm.SetParameters(parameters);
    std::vector<float> inputs(problem.Inputs.begin(), problem.Inputs.end());
    gpu::DeviceBuffer<float> deviceInputs(inputs.size());
    gpu::DeviceBuffer<kernels::FrameTarget> deviceTargets(targets.size());
    gpu::DeviceBuffer<kernels::WindowState> states(BATCH);
    gpu::ThrowIfFailed(cudaMemcpy(deviceInputs.Data(), inputs.data(), deviceInputs.Bytes(), cudaMemcpyHostToDevice), "inputs");
    gpu::ThrowIfFailed(cudaMemcpy(deviceTargets.Data(), targets.data(), deviceTargets.Bytes(), cudaMemcpyHostToDevice), "targets");
    gpu::ThrowIfFailed(cudaMemset(states.Data(), 0, states.Bytes()), "states");
    bilstm.RecordForward(deviceInputs.Data(), false, stream.Get());
    bilstm.RecordLoss(deviceTargets.Data(), states.Data(), static_cast<float>(POSITIVE_WEIGHT), stream.Get());
    bilstm.RecordBackward(false, stream.Get());
    stream.Synchronize();

    std::vector<double> reference(parameters.begin(), parameters.end());
    const std::vector<double> expectedLogits = hostLogits(problem, reference);
    const std::vector<float> logits = bilstm.Logits();
    double logitError = 0.0;

    for(size_t i = 0; i < logits.size(); ++i) logitError = std::max(logitError, std::abs(logits[i] + reference[problem.Layout.HeadBias()] - expectedLogits[i]));

    const std::vector<float> windowLosses = bilstm.WindowLosses();
    const double deviceLoss = (windowLosses[0] + windowLosses[kernels::LOSS_TERMS]) / BATCH;
    const double referenceLoss = hostLoss(problem, reference);
    const std::vector<float> gradients = bilstm.Gradients();
    double differenceSquared = 0.0;
    double normSquared = 0.0;
    double worst = 0.0;

    for(size_t i = 0; i < reference.size(); ++i)
    {
        const double saved = reference[i];
        reference[i] = saved + STEP;
        const double plus = hostLoss(problem, reference);
        reference[i] = saved - STEP;
        const double minus = hostLoss(problem, reference);
        reference[i] = saved;
        const double numeric = (plus - minus) / (2.0 * STEP);
        differenceSquared += (gradients[i] - numeric) * (gradients[i] - numeric);
        normSquared += numeric * numeric;
        worst = std::max(worst, std::abs(gradients[i] - numeric));
    }

    const double relative = std::sqrt(differenceSquared / normSquared);
    std::cout << std::format("logit error {:.2e}, loss device {:.8f} host {:.8f}, gradient relative L2 {:.2e}, max abs {:.2e} over {} parameters\n", logitError, deviceLoss, referenceLoss, relative, worst, reference.size());
    checker.Expect(logitError <= 1e-5, "fp32 stepwise forward equals the double reference");
    checker.Expect(std::abs(deviceLoss - referenceLoss) <= 1e-5 * std::max(1.0, referenceLoss), "fused BCE loss equals the reference");
    checker.Expect(relative <= 1e-4, "device gradients equal central finite differences");
    return checker.Finish("gradient check");
}
