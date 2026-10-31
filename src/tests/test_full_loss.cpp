#include <core/Config.hpp>
#include <gpu/Check.hpp>
#include <gpu/DeviceBuffer.hpp>
#include <kernels/Loss.hpp>
#include <tests/TestSupport.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <random>
#include <vector>

namespace
{
    using namespace osubilstm;
    constexpr int BATCH = 3;
    constexpr int WINDOW = 48;
    constexpr int ROWS = config::OUT_FULL_SIZE;
    constexpr float STEP = 1e-1f;
    constexpr float POSITIVE_WEIGHT = 12.0f;
    constexpr int RANDOM_PROBES = 1500;
    constexpr uint32_t WINDOW_FLAGS[BATCH] = {kernels::WINDOW_TIMING_HIDDEN | kernels::WINDOW_KNOBS_HIDDEN, kernels::WINDOW_DRAFT | kernels::WINDOW_CONTEXT, kernels::WINDOW_TIMING_HIDDEN | kernels::WINDOW_CONTEXT};

    struct Region
    {
        const char* Name;
        int First;
        int Count;
    };

    constexpr Region REGIONS[] = {{"note", config::OUT_NOTE, 1}, {"type", config::OUT_TYPE, 3}, {"distance", config::OUT_DIST, config::N_DIST_BINS}, {"angle", config::OUT_ANGLE, config::N_ANGLE_BINS}, {"slider direction", config::OUT_SDIR, config::N_ANGLE_BINS}, {"slider length", config::OUT_SLEN, config::N_DIST_BINS}, {"shape", config::OUT_SHAPE, config::N_SHAPE + 1}, {"shape class", config::OUT_SHAPECLS, config::N_SHAPE_CLASSES}, {"hitsounds", config::OUT_NC, config::OUT_SIZE - config::OUT_NC}, {"beat", config::OUT_BEAT, 3}, {"tempo", config::OUT_TEMPO, config::N_TEMPO_CLASSES}, {"density", config::OUT_DENSITY, 1}, {"volume and index", config::OUT_VOLUME, config::N_VOLUME_CLASSES + config::N_SAMPLE_INDEX_CLASSES}, {"slider sounds", config::OUT_BODY_ADD, 2 * config::N_ADDITIONS}, {"knobs", config::OUT_KNOBS, config::N_KNOBS * config::N_KNOB_BINS}, {"descriptors", config::OUT_DESCRIPTORS, (config::N_DESCRIPTORS - config::N_KNOBS) * config::N_KNOB_BINS}, {"tags", config::OUT_TAGS, config::N_TAGS}, {"repeats and sv", config::OUT_REPEATS, config::N_REPEAT_CLASSES + config::N_SV_CLASSES}, {"path shapes", config::OUT_PATH_SHAPE, config::N_PATH_SHAPES}};

    kernels::FrameTarget randomTarget(std::mt19937& random)
    {
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        auto pick = [&](int count) {
            return static_cast<uint8_t>(random() % static_cast<uint32_t>(count));
        };
        kernels::FrameTarget target{};
        target.FrameFlags = kernels::FRAME_VALID | (uniform(random) < 0.8f ? kernels::FRAME_TIMED : 0) | (uniform(random) < 0.15f ? kernels::FRAME_BEAT : 0) | (uniform(random) < 0.08f ? kernels::FRAME_DOWNBEAT : 0) | (uniform(random) < 0.3f ? kernels::FRAME_KIAI : 0);
        target.TempoClass = pick(config::N_TEMPO_CLASSES);
        target.DensityQ = pick(256);

        if(uniform(random) > 0.35f) return target;

        target.Flags = kernels::TARGET_NOTE;

        for(uint8_t flag : {kernels::TARGET_POSITION_MASK, kernels::TARGET_ANGLE_MASK, kernels::TARGET_SHAPE_MASK, kernels::TARGET_HITSOUND_MASK, kernels::TARGET_PRIMARY_SLIDER, kernels::TARGET_ANGLE_VALID, kernels::TARGET_SHAPE_VALID}) target.Flags |= uniform(random) < 0.6f ? flag : 0;

        target.TypeMask = static_cast<uint8_t>(1 + pick(7));
        target.DistBin = pick(config::N_DIST_BINS);
        target.AngleBin = pick(config::N_ANGLE_BINS);
        target.SliderDirectionBin = pick(config::N_ANGLE_BINS);
        target.SliderLengthBin = pick(config::N_DIST_BINS);
        target.ShapeClass = pick(config::N_SHAPE_CLASSES);
        target.Sound = static_cast<uint8_t>(pick(16) | kernels::SOUND_HAS_HITSOUND);
        target.NormalSet = pick(config::N_SAMPLE_SETS);
        target.AdditionSet = pick(config::N_SAMPLE_SETS);
        target.SliderDuration = uniform(random);

        for(float& value : target.Shape) value = uniform(random);

        target.VolumeClass = pick(config::N_VOLUME_CLASSES);
        target.SampleIndexClass = pick(config::N_SAMPLE_INDEX_CLASSES);
        target.BodyAdditions = pick(8);
        target.EdgeAdditions = pick(8);
        target.RepeatClass = pick(config::N_REPEAT_CLASSES);
        target.SvClass = pick(config::N_SV_CLASSES);
        target.PathShape = uniform(random) < 0.8f ? pick(config::N_PATH_SHAPES) : kernels::NO_PATH_SHAPE;
        return target;
    }

    class LossProblem
    {
        public:
        LossProblem() : logits(static_cast<size_t>(BATCH) * WINDOW * ROWS), bias(ROWS), targets(static_cast<size_t>(BATCH) * WINDOW), states(BATCH), gradients(logits.Size()), biasGradient(ROWS), losses(static_cast<size_t>(BATCH) * kernels::LOSS_TERMS)
        {
            std::mt19937 random(17);
            std::normal_distribution<float> normal(0.0f, 1.0f);
            Logits.resize(logits.Size());

            for(float& value : Logits) value = normal(random);

            std::vector<float> biases(ROWS);

            for(float& value : biases) value = 0.3f * normal(random);

            std::vector<kernels::FrameTarget> frames(targets.Size());

            for(auto& target : frames) target = randomTarget(random);

            std::vector<kernels::WindowState> windows(BATCH);

            for(int b = 0; b < BATCH; ++b)
            {
                windows[b].Flags = WINDOW_FLAGS[b];

                for(float& knob : windows[b].Descriptors) knob = std::uniform_real_distribution<float>(0.0f, 1.0f)(random);
                for(float& tag : windows[b].Tags) tag = std::uniform_real_distribution<float>(0.0f, 1.0f)(random);

                windows[b].HiddenDescriptors = b == 0 ? kernels::ALL_DESCRIPTORS : 0x2AAAAAAu;
                windows[b].TagState = kernels::DESCRIPTORS_AVAILABLE | kernels::TAGS_KNOWN | kernels::TAGS_HIDDEN;
            }

            gpu::ThrowIfFailed(cudaMemcpy(bias.Data(), biases.data(), bias.Bytes(), cudaMemcpyHostToDevice), "bias");
            gpu::ThrowIfFailed(cudaMemcpy(targets.Data(), frames.data(), targets.Bytes(), cudaMemcpyHostToDevice), "targets");
            gpu::ThrowIfFailed(cudaMemcpy(states.Data(), windows.data(), states.Bytes(), cudaMemcpyHostToDevice), "states");
        }

        double Evaluate(std::vector<float>* gradient, std::vector<float>* terms, int onlyWindow = -1, int onlyTerm = kernels::LOSS_TOTAL, double termWeight = 1.0)
        {
            gpu::ThrowIfFailed(cudaMemcpy(logits.Data(), Logits.data(), logits.Bytes(), cudaMemcpyHostToDevice), "logits");
            gpu::ThrowIfFailed(cudaMemset(biasGradient.Data(), 0, biasGradient.Bytes()), "bias gradient");
            kernels::LossView view;
            view.Mode = kernels::LossMode::Full;
            view.Batch = BATCH;
            view.Window = WINDOW;
            view.OutputRows = ROWS;
            view.PositiveWeight = POSITIVE_WEIGHT;
            view.GradientScale = 1.0f / BATCH;
            view.Logits = logits.Data();
            view.Bias = bias.Data();
            view.Targets = targets.Data();
            view.States = states.Data();
            view.LogitGradients = gradients.Data();
            view.BiasGradient = biasGradient.Data();
            view.WindowLosses = losses.Data();
            kernels::LaunchLoss(view, nullptr);
            std::vector<float> values(losses.Size());
            gpu::ThrowIfFailed(cudaMemcpy(values.data(), losses.Data(), losses.Bytes(), cudaMemcpyDeviceToHost), "losses");

            if(gradient) gradient->resize(gradients.Size());
            if(gradient) gpu::ThrowIfFailed(cudaMemcpy(gradient->data(), gradients.Data(), gradients.Bytes(), cudaMemcpyDeviceToHost), "gradients");
            if(terms) *terms = values;

            double total = 0.0;

            for(int b = 0; b < BATCH; ++b) total += onlyWindow < 0 || onlyWindow == b ? termWeight * values[static_cast<size_t>(b) * kernels::LOSS_TERMS + onlyTerm] : 0.0;

            return total / BATCH;
        }

        std::vector<float> Logits;

        private:
        gpu::DeviceBuffer<float> logits;
        gpu::DeviceBuffer<float> bias;
        gpu::DeviceBuffer<kernels::FrameTarget> targets;
        gpu::DeviceBuffer<kernels::WindowState> states;
        gpu::DeviceBuffer<float> gradients;
        gpu::DeviceBuffer<float> biasGradient;
        gpu::DeviceBuffer<float> losses;
    };

    std::vector<size_t> probeIndices()
    {
        std::vector<size_t> indices;
        std::mt19937 random(3);

        for(int frame : {0, 7, 20, WINDOW - 1})
        {
            for(int b = 0; b < BATCH; ++b)
            {
                for(int row = 0; row < ROWS; ++row) indices.push_back((static_cast<size_t>(frame) * BATCH + b) * ROWS + row);
            }
        }

        for(int k = 0; k < RANDOM_PROBES; ++k) indices.push_back(random() % (static_cast<size_t>(BATCH) * WINDOW * ROWS));

        return indices;
    }
}

int main()
{
    tests::Checker checker;
    LossProblem problem;
    std::vector<float> analytic;
    std::vector<float> terms;
    problem.Evaluate(&analytic, &terms);
    std::vector<double> errorSquares(std::size(REGIONS), 0.0);
    std::vector<double> referenceSquares(std::size(REGIONS), 0.0);

    for(size_t index : probeIndices())
    {
        const float original = problem.Logits[index];
        problem.Logits[index] = original + STEP;
        const int window = static_cast<int>(index / ROWS) % BATCH;
        const int row = static_cast<int>(index % ROWS);
        const bool tag = row >= config::OUT_TAGS && row < config::OUT_TAGS + config::N_TAGS;
        const int term = tag ? kernels::LOSS_TAGS : kernels::LOSS_TOTAL;
        const double weight = tag ? config::TAG_W : 1.0;
        const double above = problem.Evaluate(nullptr, nullptr, window, term, weight);
        problem.Logits[index] = original - STEP;
        const double below = problem.Evaluate(nullptr, nullptr, window, term, weight);
        problem.Logits[index] = original;
        const double numeric = (above - below) / (2.0 * STEP);

        for(size_t r = 0; r < std::size(REGIONS); ++r)
        {
            if(row < REGIONS[r].First || row >= REGIONS[r].First + REGIONS[r].Count) continue;

            errorSquares[r] += (numeric - analytic[index]) * (numeric - analytic[index]);
            referenceSquares[r] += numeric * numeric;
        }
    }

    for(size_t r = 0; r < std::size(REGIONS); ++r)
    {
        const double relative = std::sqrt(errorSquares[r] / std::max(referenceSquares[r], 1e-30));
        std::cout << std::format("{:>18}: gradient norm {:.3e}, relative error {:.2e}\n", REGIONS[r].Name, std::sqrt(referenceSquares[r]), relative);
        checker.Expect(referenceSquares[r] > 0.0 && relative < 2e-2, std::format("{} gradient matches finite differences", REGIONS[r].Name));
    }

    for(size_t i = 0; i < problem.Logits.size(); ++i) problem.Logits[i] = (i % 3 == 0 ? 40.0f : (i % 3 == 1 ? -40.0f : problem.Logits[i]));

    std::vector<float> saturatedGradient;
    std::vector<float> saturatedTerms;
    const double saturated = problem.Evaluate(&saturatedGradient, &saturatedTerms);
    const bool termsFinite = std::ranges::all_of(saturatedTerms, [](float value) { return std::isfinite(value); });
    const bool gradientsFinite = std::ranges::all_of(saturatedGradient, [](float value) { return std::isfinite(value); });
    std::cout << std::format("saturated logits (+-40): total {:.3f}, terms finite {}, gradients finite {}\n", saturated, termsFinite, gradientsFinite);
    checker.Expect(std::isfinite(saturated) && termsFinite && gradientsFinite, "saturated logits keep every loss term and gradient finite");

    const float drafted = terms[kernels::LOSS_TERMS + kernels::LOSS_BEAT] + terms[kernels::LOSS_TERMS + kernels::LOSS_TEMPO] + terms[kernels::LOSS_TERMS + kernels::LOSS_DENSITY];
    checker.Expect(drafted == 0.0f, "a drafted window with visible timing trains no tempo, beat or density head");
    checker.Expect(terms[kernels::LOSS_BEAT] > 0.0f && terms[kernels::LOSS_TEMPO] > 0.0f && terms[kernels::LOSS_DENSITY] > 0.0f, "a rhythm window with hidden timing trains them");
    return checker.Finish("full loss");
}
