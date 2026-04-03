#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <data/WindowSampler.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <model/BiLstmModel.hpp>
#include <model/LegacyWeights.hpp>
#include <model/RhythmModel.hpp>
#include <pack/PackReader.hpp>
#include <tests/PackFixture.hpp>
#include <tests/ReferenceData.hpp>

#include <cuda_fp16.h>

#include <cmath>
#include <format>
#include <iostream>
#include <random>

namespace
{
    namespace bl = osubilstm;
    constexpr int BATCH = 64;
    constexpr int REFERENCE_WINDOWS = 8;
    constexpr int RHYTHM_ROWS = bl::config::RHYTHM_INPUT_SIZE;
    constexpr float THRESHOLD = 0.8f;
    constexpr int TOLERANCE_FRAMES = 2;

    struct Song
    {
        std::string Id;
        bl::tests::ReferenceDiff Index;
    };

    struct Onsets
    {
        long Hits = 0;
        long Predicted = 0;
        long Expected = 0;

        double F1() const { return Predicted + Expected > 0 ? 2.0 * Hits / static_cast<double>(Predicted + Expected) : 0.0; }
    };

    std::map<uint32_t, Song> matchedSongs(const bl::pack::PackReader& pack)
    {
        std::set<std::string> names;

        for(const bl::pack::SetRecord& set : pack.Sets()) names.emplace(pack.String(set.Name));

        const auto index = bl::tests::LoadSongIndex(std::filesystem::path(bl::tests::ProcessedDirectory()) / "song_index.bin", names);
        std::map<uint32_t, Song> songs;

        for(const auto& [id, diff] : index)
        {
            for(const bl::pack::SetRecord& set : pack.Sets())
            {
                if(pack.String(set.Name) != id.substr(0, id.rfind("_d"))) continue;

                const bl::pack::DiffRecord* match = bl::tests::MatchDiff(pack, set, diff);

                if(match) songs[static_cast<uint32_t>(match - pack.Diffs().data())] = {id, diff};
            }
        }

        return songs;
    }

    std::vector<float> referenceInputs(const std::vector<bl::kernels::WindowRef>& windows, const std::map<uint32_t, Song>& songs, const bl::model::ModelShape& shape)
    {
        const int window = bl::config::WINDOW_SIZE;
        std::vector<float> inputs(static_cast<size_t>(window) * BATCH * shape.InputStride, 0.0f);

        for(int b = 0; b < BATCH; ++b)
        {
            const Song& song = songs.at(windows[b].Diff);
            const bl::tests::ReferenceMatrix stored = bl::tests::LoadMatrix(std::filesystem::path(bl::tests::ProcessedDirectory()) / (song.Id + ".mfcc.bin"));
            const int actual = std::min(window, stored.Columns - static_cast<int>(windows[b].Start));

            for(int t = 0; t < actual; ++t)
            {
                const int frame = static_cast<int>(windows[b].Start) + t;
                float* column = inputs.data() + (static_cast<size_t>(t) * BATCH + b) * shape.InputStride;

                for(int row = 0; row < bl::config::STORED_INPUT_SIZE; ++row) column[row] = stored.At(row, frame);

                column[bl::config::DENSITY_ROW] = static_cast<float>(std::clamp(song.Index.Density / bl::config::DENSITY_MAX, 0.0, 1.0));
                column[bl::config::PROGRESS_ROW] = static_cast<float>(frame) / static_cast<float>(song.Index.Frames);

                for(int k = 0; k < bl::config::N_STYLE; ++k) column[bl::config::STYLE_ROW + k] = song.Index.Style[k];
            }
        }

        return inputs;
    }

    std::vector<float> probabilities(bl::model::BiLstmModel& bilstm, const void* inputs, float bias, bl::gpu::Stream& stream)
    {
        bilstm.RecordForward(inputs, false, stream.Get());
        stream.Synchronize();
        std::vector<float> values = bilstm.Logits();

        for(float& value : values) value = 1.0f / (1.0f + std::exp(-(value + bias)));

        return values;
    }

    std::vector<float> referenceProbabilities(const std::string& checkpoint, const std::vector<float>& inputs, int stride)
    {
        const int window = bl::config::WINDOW_SIZE;
        ::model::RhythmModel reference(false);
        reference.Load(checkpoint);
        std::vector<Eigen::MatrixXf> windows(REFERENCE_WINDOWS, Eigen::MatrixXf(RHYTHM_ROWS, window));

        for(int b = 0; b < REFERENCE_WINDOWS; ++b)
        {
            for(int t = 0; t < window; ++t)
            {
                for(int row = 0; row < RHYTHM_ROWS; ++row) windows[b](row, t) = inputs[(static_cast<size_t>(t) * BATCH + b) * stride + row];
            }
        }

        const std::vector<Eigen::MatrixXd> output = reference.ForwardBatch(windows, false);
        std::vector<float> values(static_cast<size_t>(window) * BATCH, 0.0f);

        for(int b = 0; b < REFERENCE_WINDOWS; ++b)
        {
            for(int t = 0; t < window; ++t) values[static_cast<size_t>(t) * BATCH + b] = static_cast<float>(output[b](0, t));
        }

        return values;
    }

    void countOnsets(const std::vector<float>& probability, const std::vector<bl::kernels::FrameTarget>& targets, int window, Onsets& onsets)
    {
        for(int b = 0; b < BATCH; ++b)
        {
            std::vector<int> truth;
            std::vector<int> predicted;

            for(int t = 0; t < window; ++t)
            {
                if(targets[static_cast<size_t>(b) * window + t].Flags & bl::kernels::TARGET_NOTE) truth.push_back(t);

                const float p = probability[static_cast<size_t>(t) * BATCH + b];
                bool peak = p >= THRESHOLD;

                for(int d = -bl::config::PEAK_RADIUS; d <= bl::config::PEAK_RADIUS && peak; ++d)
                {
                    const int u = t + d;

                    if(d == 0 || u < 0 || u >= window) continue;

                    const float q = probability[static_cast<size_t>(u) * BATCH + b];
                    peak = !(q > p || (q == p && u < t));
                }

                if(peak) predicted.push_back(t);
            }

            size_t i = 0;
            size_t j = 0;

            while(i < predicted.size() && j < truth.size())
            {
                if(std::abs(predicted[i] - truth[j]) <= TOLERANCE_FRAMES)
                {
                    ++onsets.Hits;
                    ++i;
                    ++j;
                }
                else if(predicted[i] < truth[j])
                {
                    ++i;
                }
                else
                {
                    ++j;
                }
            }

            onsets.Predicted += static_cast<long>(predicted.size());
            onsets.Expected += static_cast<long>(truth.size());
        }
    }

    struct Difference
    {
        double Max = 0.0;
        double Mean = 0.0;
    };

    Difference compare(const std::vector<float>& left, const std::vector<float>& right, int windows)
    {
        Difference difference;
        size_t count = 0;

        for(size_t i = 0; i < left.size(); ++i)
        {
            if(static_cast<int>(i % BATCH) >= windows) continue;

            const double delta = std::abs(left[i] - right[i]);
            difference.Max = std::max(difference.Max, delta);
            difference.Mean += delta;
            ++count;
        }

        difference.Mean /= static_cast<double>(count);
        return difference;
    }

    std::vector<float> withNoise(std::vector<float> values, int stride, float sigma)
    {
        std::mt19937 random(5);
        std::normal_distribution<float> normal(0.0f, sigma);

        for(size_t i = 0; i < values.size(); ++i)
        {
            if(static_cast<int>(i % stride) < bl::config::N_MFCC) values[i] += normal(random);
        }

        return values;
    }

    std::vector<__half> toHalves(const std::vector<float>& values)
    {
        std::vector<__half> halves(values.size());

        for(size_t i = 0; i < values.size(); ++i) halves[i] = __float2half_rn(values[i]);

        return halves;
    }
}

int main()
{
    const std::string checkpoint = bl::tests::EnvironmentOr("OSUBILSTM_RHYTHM_CHECKPOINT", "/mnt/Fat SSD/Osu-LSTM/Checkpoint/runs/AriaTech4/rhythm/rhythm_best.json");

    if(!bl::tests::ReferenceDataAvailable() || !std::filesystem::exists(checkpoint))
    {
        std::cout << "rhythm parity: reference data or checkpoint not found, skipped\n";
        return bl::tests::SKIPPED;
    }

    bl::tests::Checker checker;
    const std::filesystem::path directory = bl::tests::FixturePack(40);
    const bl::pack::PackReader pack(directory);
    const bl::data::DeviceDataset dataset(pack, directory, bl::data::Residency::Automatic, 1u << 30);
    const std::map<uint32_t, Song> songs = matchedSongs(pack);
    bl::data::SamplerOptions options;
    options.Part = bl::data::Split::All;
    options.Shuffle = true;
    options.Seed = 21;
    bl::data::WindowSampler sampler(pack, options);
    std::vector<bl::kernels::WindowRef> windows;

    for(const bl::kernels::WindowRef& window : sampler.NextEpoch())
    {
        if(songs.contains(window.Diff) && windows.size() < BATCH) windows.push_back(window);
    }

    bl::model::ModelOptions modelOptions;
    modelOptions.Batch = BATCH;
    modelOptions.Dropout = 0.0f;
    const bl::model::LegacyModel legacy = bl::model::LoadOsuLstmRhythm(checkpoint);
    const std::vector<float> parameters = bl::model::ImportLegacy(legacy, bl::model::ParameterLayout(modelOptions.Shape));
    const float bias = legacy.HeadBias[0];
    const std::vector<float> floatInputs = referenceInputs(windows, songs, modelOptions.Shape);

    bl::gpu::BlasLt blas(32u << 20);
    bl::gpu::Stream stream;
    modelOptions.Precision = bl::kernels::Precision::Float32;
    modelOptions.Kernel = bl::model::RecurrentKernel::Stepwise;
    bl::model::BiLstmModel exact(modelOptions, blas);
    exact.SetParameters(parameters);
    bl::gpu::DeviceBuffer<float> deviceFloat(floatInputs.size());
    bl::gpu::ThrowIfFailed(cudaMemcpy(deviceFloat.Data(), floatInputs.data(), deviceFloat.Bytes(), cudaMemcpyHostToDevice), "float inputs");
    const std::vector<float> oursFloat = probabilities(exact, deviceFloat.Data(), bias, stream);

    modelOptions.Precision = bl::kernels::Precision::Float16;
    modelOptions.Kernel = bl::model::RecurrentKernel::Persistent;
    bl::model::BiLstmModel fast(modelOptions, blas);
    fast.SetParameters(parameters);
    const std::vector<__half> halfInputs = toHalves(floatInputs);
    bl::gpu::DeviceBuffer<__half> deviceHalf(halfInputs.size());
    bl::gpu::ThrowIfFailed(cudaMemcpy(deviceHalf.Data(), halfInputs.data(), deviceHalf.Bytes(), cudaMemcpyHostToDevice), "half inputs");
    const std::vector<float> oursHalf = probabilities(fast, deviceHalf.Data(), bias, stream);

    bl::kernels::BatchLayout layout;
    layout.Batch = BATCH;
    bl::data::BatchAssembler assembler(dataset, layout, bl::kernels::Precision::Float16, windows.size());
    assembler.SetWindows(windows, stream.Get());
    bl::gpu::DeviceBuffer<int> step(1);
    bl::gpu::ThrowIfFailed(cudaMemset(step.Data(), 0, sizeof(int)), "step");
    assembler.Record(step.Data(), bl::kernels::AugmentSettings{}, stream.Get());
    const std::vector<float> oursPacked = probabilities(fast, assembler.Inputs(), bias, stream);
    std::vector<bl::kernels::FrameTarget> targets(static_cast<size_t>(BATCH) * layout.Window);
    bl::gpu::ThrowIfFailed(cudaMemcpy(targets.data(), assembler.Targets(), targets.size() * sizeof(bl::kernels::FrameTarget), cudaMemcpyDeviceToHost), "targets");

    const std::vector<__half> noisyInputs = toHalves(withNoise(floatInputs, modelOptions.Shape.InputStride, static_cast<float>(pack.Index().QuantizationRms)));
    bl::gpu::ThrowIfFailed(cudaMemcpy(deviceHalf.Data(), noisyInputs.data(), deviceHalf.Bytes(), cudaMemcpyHostToDevice), "noisy inputs");
    const std::vector<float> oursNoisy = probabilities(fast, deviceHalf.Data(), bias, stream);
    const std::vector<float> reference = referenceProbabilities(checkpoint, floatInputs, modelOptions.Shape.InputStride);
    const Difference exactVsReference = compare(oursFloat, reference, REFERENCE_WINDOWS);
    const Difference halfVsExact = compare(oursHalf, oursFloat, BATCH);
    const Difference packedVsFloat = compare(oursPacked, oursHalf, BATCH);
    const Difference noiseVsFloat = compare(oursNoisy, oursHalf, BATCH);
    Onsets floatOnsets;
    Onsets packedOnsets;
    countOnsets(oursHalf, targets, layout.Window, floatOnsets);
    countOnsets(oursPacked, targets, layout.Window, packedOnsets);

    std::cout << std::format("fp32 ours vs osu-lstm RhythmModel ({} windows): max |dp| {:.2e}, mean {:.2e}\n", REFERENCE_WINDOWS, exactVsReference.Max, exactVsReference.Mean);
    std::cout << std::format("fp16 persistent vs fp32 ({} windows): max |dp| {:.2e}, mean {:.2e}\n", BATCH, halfVsExact.Max, halfVsExact.Mean);
    std::cout << std::format("int8 pack inputs vs float32 .mfcc.bin inputs (fp16 model): max |dp| {:.2e}, mean {:.2e}\n", packedVsFloat.Max, packedVsFloat.Mean);
    std::cout << std::format("same-RMS gaussian noise ({:.4f} sigma) vs float32 inputs: max |dp| {:.2e}, mean {:.2e}\n", pack.Index().QuantizationRms, noiseVsFloat.Max, noiseVsFloat.Mean);
    std::cout << std::format("F1(+-2, threshold {}) float32 inputs {:.4f}, int8 inputs {:.4f} ({} notes)\n", THRESHOLD, floatOnsets.F1(), packedOnsets.F1(), floatOnsets.Expected);
    checker.Expect(exactVsReference.Max <= 1e-4, "fp32 model reproduces osu-lstm RhythmModel");
    checker.Expect(halfVsExact.Max <= 1e-2 && halfVsExact.Mean <= 1e-3, "fp16 persistent model within tolerance of fp32");
    checker.Expect(packedVsFloat.Mean <= noiseVsFloat.Mean && packedVsFloat.Max <= noiseVsFloat.Max, "int8 MFCC moves the outputs less than gaussian noise of the same RMS");
    checker.Expect(std::abs(floatOnsets.F1() - packedOnsets.F1()) <= 0.003, "int8 MFCC keeps the onset F1");
    return checker.Finish("rhythm parity");
}
