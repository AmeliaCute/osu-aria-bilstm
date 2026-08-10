#include <gpu/Check.hpp>
#include <model/LegacyWeights.hpp>
#include <model/Widening.hpp>
#include <train/StageRunner.hpp>
#include <train/Trainer.hpp>

#include <filesystem>
#include <format>
#include <iostream>

namespace osubilstm::train
{
    namespace
    {
        constexpr size_t TRAINING_RESERVE_BYTES = 3ull << 30;
        constexpr size_t BLAS_WORKSPACE_BYTES = 32u << 20;
        constexpr const char* PLACEMENTS[] = {"automatic", "device", "pinned host", "streamed from disk"};

        std::optional<Checkpoint> loadIfPresent(const std::filesystem::path& path)
        {
            if(!std::filesystem::exists(path)) return std::nullopt;

            std::cout << std::format("[resume] {}\n", path.string());
            return LoadCheckpoint(path);
        }

        std::vector<float> freshParameters(const model::ModelShape& shape, uint32_t seed)
        {
            const model::ParameterLayout layout(shape);
            std::vector<float> parameters = model::ImportLegacy(model::InitialRhythmModel(shape, seed), layout);

            if(shape.OutputRows > 1) model::InitializeFullHead(layout, seed, parameters);

            return parameters;
        }

        std::vector<float> fullStart(const TrainOptions& options)
        {
            const model::ParameterLayout fullLayout(model::FullModelShape());

            if(!options.InitCheckpoint.empty())
            {
                const Checkpoint initial = LoadCheckpoint(options.InitCheckpoint);
                std::cout << std::format("[full] starting from {}\n", options.InitCheckpoint.string());

                if(initial.Shape.OutputRows == fullLayout.Shape().OutputRows && initial.Parameters.size() == fullLayout.Count()) return initial.Parameters;

                return model::WidenParameters(model::ParameterLayout(initial.Shape), initial.Parameters, fullLayout, options.Seed);
            }

            const std::filesystem::path rhythmBest = options.RunDirectory / "rhythm_best.ckpt";

            if(!std::filesystem::exists(rhythmBest)) return freshParameters(model::FullModelShape(), options.Seed);

            std::cout << std::format("[full] widening {} into the full model\n", rhythmBest.string());
            const Checkpoint rhythm = LoadCheckpoint(rhythmBest);
            return model::WidenParameters(model::ParameterLayout(rhythm.Shape), rhythm.Parameters, fullLayout, options.Seed);
        }

        void describe(const pack::PackReader& pack, const data::DeviceDataset& dataset)
        {
            size_t free = 0;
            size_t total = 0;
            gpu::ThrowIfFailed(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
            std::cout << std::format("[data] {} sets, {} difficulties, pack {}, {:.2f} GB of VRAM in use\n", pack.Sets().size(), pack.Diffs().size(), PLACEMENTS[static_cast<int>(dataset.Placement())], static_cast<double>(total - free) / 1e9);
        }
    }

    RunOutcome RunTraining(const TrainOptions& options, const std::atomic<bool>& stopRequested)
    {
        std::filesystem::create_directories(options.RunDirectory);
        const pack::PackReader pack(options.PackDirectory);
        const data::DeviceDataset dataset(pack, options.PackDirectory, options.Placement, TRAINING_RESERVE_BYTES);
        const gpu::BlasLt blas(BLAS_WORKSPACE_BYTES);
        const gpu::Stream stream;
        const SharedResources shared{options, pack, dataset, blas, stream, stopRequested};
        describe(pack, dataset);
        std::optional<Checkpoint> full = loadIfPresent(options.RunDirectory / "full_last.ckpt");

        if(!full && options.RhythmEpochs > 0)
        {
            const std::optional<Checkpoint> rhythm = loadIfPresent(options.RunDirectory / "rhythm_last.ckpt");

            if(!rhythm || !rhythm->State.Finished)
            {
                StageRunner runner(shared, Stage::Rhythm, rhythm, rhythm ? std::vector<float>() : freshParameters(model::ModelShape{}, options.Seed));

                if(runner.Run() == RunOutcome::Interrupted) return RunOutcome::Interrupted;
            }
        }

        if(options.FullEpochs <= 0) return RunOutcome::Finished;

        if(full && full->State.Finished)
        {
            std::cout << "[full] already finished\n";
            return RunOutcome::Finished;
        }

        StageRunner runner(shared, Stage::Full, full, full ? std::vector<float>() : fullStart(options));
        return runner.Run();
    }
}
